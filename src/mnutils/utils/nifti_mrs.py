"""Read a NIfTI-MRS file into an ``xr.DataArray`` of FIDs.

Deliberately standalone: it needs only ``numpy``, ``xarray`` and ``nibabel`` and imports nothing
else from MNUtils, so it can move to ``xmris`` unchanged. The NIfTI-MRS JSON header extension
(code 44) is parsed here directly, so the ``nifti-mrs`` package is not a runtime dependency (it is
only a test oracle).

Conventions, all fixed by the NIfTI-MRS standard rather than chosen here:

- The data are ``(x, y, z, time, dim_5, dim_6, dim_7)``; the dwell time is ``pixdim[4]``.
- The standard stores the complex conjugate of the FID convention that ``xmris`` and FSL-MRS use
  (``spectrum = fft(fid)``, ppm rising with frequency). Reading therefore conjugates once, exactly
  as the ``nifti-mrs`` package does on ``nii[:]``. Nothing else is done to the data: a GE chop
  (``(-1)**n``) is a vendor detail the converter removes before writing.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import xarray as xr

__all__ = ["read_nifti_mrs"]

_HDR_EXT_CODE = 44
_REQUIRED_KEYS = ("SpectrometerFrequency", "ResonantNucleus")

# Nominal ppm at the carrier when the file gives no ``SpecFreqChemShift`` (the nifti-mrs defaults).
_DEFAULT_SHIFT_PPM = {"1H": 4.65, "2H": 4.8}

# Gyromagnetic ratio / 2pi in MHz/T, for the derived ``field_strength`` attribute.
_GYRO_MHZ_PER_T = {"1H": 42.576, "2H": 6.536, "13C": 10.7084, "31P": 17.235}

_SPATIAL_DIMS = ("i", "j", "k")
_TAG_NAMES = {"DIM_DYN": "averages", "DIM_COIL": "coil"}


def _first(value):
    """First element of a one-per-spectral-axis list, or the scalar itself.

    Some writers wrap a value as ``{"Value": ..., "Description": ...}``; that is unwrapped too.
    """
    if isinstance(value, dict) and "Value" in value:
        value = value["Value"]
    return value[0] if isinstance(value, list | tuple) else value


def _read_hdr_ext(img: nib.Nifti1Image, path: Path) -> dict:
    intent = bytes(img.header["intent_name"]).decode("ascii", "replace").strip("\x00")
    if not intent.startswith("mrs_v"):
        raise ValueError(
            f"{path} is not NIfTI-MRS: intent_name is {intent!r}, expected 'mrs_v<major>_<minor>'."
        )
    exts = [e for e in img.header.extensions if e.get_code() == _HDR_EXT_CODE]
    if not exts:
        raise ValueError(f"{path} has no NIfTI-MRS JSON header extension (code 44).")
    hdr = json.loads(bytes(exts[0].get_content()).decode("utf-8"))
    missing = [k for k in _REQUIRED_KEYS if k not in hdr]
    if missing:
        raise ValueError(
            f"{path}: NIfTI-MRS header extension is missing required key(s) {missing}."
        )
    return hdr


def _dwell_seconds(img: nib.Nifti1Image, path: Path) -> float:
    dwell = float(img.header["pixdim"][4])
    unit = img.header.get_xyzt_units()[1]
    dwell *= {"msec": 1e-3, "usec": 1e-6}.get(unit, 1.0)
    if not dwell > 0:
        raise ValueError(f"{path}: dwell time (pixdim[4]) must be positive, got {dwell}.")
    return dwell


def _tag_dim_names(hdr: dict, ndim: int, path: Path) -> list[str]:
    names: list[str] = []
    for axis in range(4, ndim):  # numpy axis 4.. is NIfTI dim_5..
        key = f"dim_{axis + 1}"
        if key not in hdr:
            raise ValueError(f"{path}: data has {ndim} dimensions but the header lacks {key!r}.")
        tag = str(hdr[key])
        names.append(_TAG_NAMES.get(tag, tag.removeprefix("DIM_").lower()))
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate dimension tags {names}.")
    return names


def read_nifti_mrs(path: str | Path, *, carrier_ppm: float | None = None) -> xr.DataArray:
    """Read a NIfTI-MRS file as a time-domain ``xr.DataArray``.

    Parameters
    ----------
    path : str or Path
        A ``.nii`` or ``.nii.gz`` NIfTI-MRS file (v0.2 or newer).
    carrier_ppm : float, optional
        Chemical shift at 0 Hz. Defaults to the file's ``SpecFreqChemShift`` (else the nucleus
        default: 4.65 for 1H, 4.8 for 2H, 0 otherwise) plus ``RxOffset`` (else 0).

    Returns
    -------
    xr.DataArray
        Complex FIDs in the ``xmris`` convention (the standard's stored conjugate is undone).
        Single-voxel data (all spatial dimensions of size 1) has dims ``(*tags, "time")``;
        spectroscopic imaging has ``("time", "i", "j", "k", *tags)``. ``DIM_DYN`` is named
        ``"averages"``, ``DIM_COIL`` ``"coil"``, any other tag its lower-cased name without
        ``DIM_`` (``DIM_USER_0`` becomes ``"user_0"``). Coordinates: ``time`` in seconds
        (``n * dwell``) and ``i``/``j``/``k`` indices; tag dimensions carry none.

        ``attrs``: ``reference_frequency`` (MHz), ``carrier_ppm``, ``spectral_width`` (Hz),
        ``dwell_time`` (s), ``nucleus``, ``field_strength`` (T, ``nan`` for an unlisted nucleus),
        ``units`` (``"a.u."``), ``affine`` (16 values in row-major order), and ``deadtime`` (s)
        when the file has ``EchoTime``.

    Raises
    ------
    ValueError
        If the file is not NIfTI-MRS, lacks the JSON extension, ``SpectrometerFrequency`` or
        ``ResonantNucleus``, has a non-positive dwell time, or has a dimension beyond the fourth
        without a ``dim_N`` tag.
    """
    path = Path(path)
    img = nib.load(path)
    hdr = _read_hdr_ext(img, path)
    dwell = _dwell_seconds(img, path)

    data = np.conj(np.asarray(img.dataobj))
    if not np.iscomplexobj(data):
        raise ValueError(f"{path}: NIfTI-MRS data must be complex, got {data.dtype}.")
    if data.ndim < 4:
        raise ValueError(
            f"{path}: NIfTI-MRS data must have at least 4 dimensions, got {data.ndim}."
        )

    tags = _tag_dim_names(hdr, data.ndim, path)
    n_time = data.shape[3]
    freq = float(_first(hdr["SpectrometerFrequency"]))
    nucleus = str(_first(hdr["ResonantNucleus"]))

    if carrier_ppm is None:
        shift = hdr.get("SpecFreqChemShift", _DEFAULT_SHIFT_PPM.get(nucleus, 0.0))
        carrier_ppm = float(_first(shift)) + float(_first(hdr.get("RxOffset", 0.0)))

    spatial = data.shape[:3]
    if spatial == (1, 1, 1):
        dims = [*tags, "time"]
        data = data.reshape(n_time, *data.shape[4:])
        data = np.moveaxis(data, 0, -1)
        coords: dict = {}
    else:
        dims = ["time", *_SPATIAL_DIMS, *tags]
        data = np.moveaxis(data, 3, 0)
        coords = {d: np.arange(n) for d, n in zip(_SPATIAL_DIMS, spatial, strict=True)}
    coords["time"] = np.arange(n_time) * dwell

    gyro = _GYRO_MHZ_PER_T.get(nucleus)
    attrs: dict = {
        "reference_frequency": freq,
        "carrier_ppm": float(carrier_ppm),
        "spectral_width": 1.0 / dwell,
        "dwell_time": dwell,
        "nucleus": nucleus,
        "field_strength": freq / gyro if gyro else float("nan"),
        "units": "a.u.",
        "affine": np.asarray(img.affine).ravel().tolist(),
    }
    if "EchoTime" in hdr:
        attrs["deadtime"] = float(_first(hdr["EchoTime"]))

    return xr.DataArray(data, dims=dims, coords=coords, attrs=attrs)
