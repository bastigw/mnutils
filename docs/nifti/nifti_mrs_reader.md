---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: .venv
  language: python
  name: python3
---

(nifti-mrs-reader)=
# Reading raw FIDs from a NIfTI-MRS file

A collaborator sends you the FIDs of a series. You would like an `xr.DataArray` you can hand to
`xmris`, without MATLAB, without GE's SDK and without installing the converter that wrote the
file. NIfTI-MRS is the vendor-neutral container for exactly that, and
[`read_nifti_mrs()`](#mnutils.utils.nifti_mrs.read_nifti_mrs) turns one into the same kind of
array `series.fids` is built from. This is also how MNUtils loads raw FIDs: `series.fids` reads
`SeriesN_raw_fids.nii.gz` from the series folder with this reader and nothing else (`mnutils.matlab`
and the archive-decoding path were removed; a converter writes the file before MNUtils is
involved, and a series without it fails loudly). This page checks the reader against the reference `nifti-mrs`
library, then follows it into `series.fids`.

| Function | What it does here |
|---|---|
| [`read_nifti_mrs()`](#mnutils.utils.nifti_mrs.read_nifti_mrs) | reads a NIfTI-MRS file into a time-domain `DataArray` |
| [`MRSSeries`](#mnutils.GESeries.MRSSeries) | gives you `series.fids` and the `.mat` header values we compare against |
| [`load_raw_fids()`](#mnutils.utils.data_loaders.load_raw_fids) | finds `SeriesN_raw_fids.nii.gz` and reads it |

```{code-cell} ipython3
:tags: [remove-cell]

import numpy.typing  # noqa: F401  (nifti-mrs 1.4.1 uses np.typing without importing it)
from loguru import logger

logger.remove()
```

```{code-cell} ipython3
import nibabel as nib
import numpy as np
from nifti_mrs.nifti_mrs import NIFTI_MRS

from mnutils.GESeries import MRSSeries
from mnutils.testing import build_fake_exam
from mnutils.utils.nifti_mrs import read_nifti_mrs

DATA_FOLDER = build_fake_exam("brain_mrs_mrsi_exam") / "data"
nii_path = DATA_FOLDER / "ExamHeVo18anon" / "Series6" / "Series6_raw_fids.nii.gz"
fids = read_nifti_mrs(nii_path)
fids
```

(nifti-mrs-reader-oracle)=
## 1. Does it agree with the reference library?

> **How would I know the reader didn't just invent a convention?**

The `nifti-mrs` package (FSL) is the standard's reference implementation, so it is the oracle. It
is a dev-only dependency: the reader parses the file itself with `nibabel`. One detail matters
for the comparison. The standard stores the complex conjugate of the convention `xmris` uses, and
`nii[:]` conjugates on read. The reader does the same, once, and nothing else: the converter has
already removed any GE chop, so there is nothing to un-chop here.

```{code-cell} ipython3
lib = NIFTI_MRS(nii_path)
lib_data = lib[:]  # (x, y, z, time, dyn)

print(lib.dim_tags[0], lib_data.shape, "->", fids.dims, fids.shape)
np.testing.assert_array_equal(lib_data[0, 0, 0].T, fids.values)
```

The axes the library derives from the header are the ones the reader's attributes imply:

```{code-cell} ipython3
ppm = fids.xmr.to_spectrum().xmr.to_ppm().coords["chemical_shift"].values

print(lib.nucleus, lib.spectrometer_frequency, lib.dwelltime, fids.attrs["nucleus"])
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: reader == nifti-mrs library, data and implied axes/attrs
np.testing.assert_array_equal(lib_data[0, 0, 0].T, fids.values, err_msg="data")
np.testing.assert_allclose(fids["time"].values, lib.axes.timeAxis, err_msg="time axis")
np.testing.assert_allclose(ppm, lib.axes.ppmAxisShift, err_msg="ppm axis")
assert fids.attrs["reference_frequency"] == lib.spectrometer_frequency[0]
assert fids.attrs["nucleus"] == lib.nucleus[0]
np.testing.assert_allclose(fids.attrs["spectral_width"], lib.spectralwidth)
np.testing.assert_allclose(fids.attrs["dwell_time"], lib.dwelltime)
np.testing.assert_allclose(fids.attrs["field_strength"], lib.field_strength)
np.testing.assert_allclose(fids.attrs["carrier_ppm"], lib.SpecFreqChemShift + lib.RxOffset)
```

(nifti-mrs-reader-mat)=
## 2. Is this what `series.fids` gives me?

> **I load series through `MRSSeries`. Does it go through this reader?**

Yes. The fixture's NIfTI-MRS was written from the same simulated peaks as the synthetic `.mat`,
the way a converter would write it: un-chopped, conjugate stored. `series.fids` finds it by name
and returns the reader's array, so there is no un-chopping or conjugating left on the MNUtils side.

```{code-cell} ipython3
from mnutils.utils.data_loaders import load_raw_fids

series = MRSSeries(DATA_FOLDER, 6)
loaded, loaded_path = load_raw_fids(DATA_FOLDER, 6)
np.testing.assert_array_equal(fids.values, series.fids.values)
print(loaded_path.name, series.fids.dims, "==", fids.dims)
```

The header values still come from the `.mat`, so they are a second opinion on the file. The ppm
axis comes out of `xmris` from the reader's attributes. The `.mat` path builds its axis
with `np.linspace(-sw/2, sw/2, n)`, which includes both endpoints, while an FFT grid does not; the
two agree at the start and drift apart by one bin at the far end.

```{code-cell} ipython3
spec = fids.xmr.to_spectrum().xmr.to_ppm()
bin_ppm = fids.attrs["spectral_width"] / fids.sizes["time"] / fids.attrs["reference_frequency"]
drift = np.abs(spec["chemical_shift"].values - series.spec["chemical_shift"].values)
print(f"max ppm difference {drift.max():.3f} (one bin = {bin_ppm:.3f})")
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: series.fids == reader (and load_raw_fids), ppm axis and header values agree with the .mat
assert loaded_path.name == "Series6_raw_fids.nii.gz"
np.testing.assert_array_equal(loaded.values, fids.values)
np.testing.assert_array_equal(fids.values, series.fids.values, err_msg="fids")
assert fids.dims == series.fids.dims
np.testing.assert_allclose(fids["time"].values, series.fids["time"].values, err_msg="time")
assert drift.max() <= bin_ppm * (1 + 1e-9)
np.testing.assert_allclose(
    spec["chemical_shift"].values[0], series.spec["chemical_shift"].values[0], err_msg="ppm start"
)
for key in ("reference_frequency", "carrier_ppm", "spectral_width", "deadtime"):
    np.testing.assert_allclose(fids.attrs[key], series.fids.attrs[key], err_msg=key)
np.testing.assert_allclose(fids.attrs["field_strength"], series.fids.attrs["field_strength"], rtol=1e-3)
```

`field_strength` is the one value that is derived rather than copied: the file has no field
strength, so it is `SpectrometerFrequency` divided by the nucleus's gyromagnetic ratio (3.0006 T
against the header's nominal 3.0 T).

(nifti-mrs-reader-dims)=
## 3. What happens to extra dimensions?

Beyond the fourth axis the standard lets a file carry up to three tagged dimensions. The reader
names them so they line up with the `.mat` path: `DIM_DYN` is `averages`, `DIM_COIL` is `coil`,
anything else is its lower-cased tag (`DIM_USER_0` is `user_0`). Single-voxel files drop the three
spatial axes and put `time` last; imaging files keep `i, j, k` and put `time` first, as
`MRSISeries.fids` does.

```{code-cell} ipython3
import tempfile
from pathlib import Path

from nifti_mrs.create_nmrs import gen_nifti_mrs

rng = np.random.default_rng(0)
raw = rng.standard_normal((1, 1, 1, 64, 4, 3, 2)) + 1j * rng.standard_normal((1, 1, 1, 64, 4, 3, 2))
tags = ["DIM_COIL", "DIM_DYN", "DIM_USER_0"]
multi = gen_nifti_mrs(raw, 2e-4, 19.612, "2H", dim_tags=tags)

tmp = Path(tempfile.mkdtemp())
multi.save(tmp / "multi.nii.gz")
da = read_nifti_mrs(tmp / "multi.nii.gz")
print(da.dims, da.shape)
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: tagged dims named and ordered; values equal the library's, nothing reordered wrongly
assert da.dims == ("coil", "averages", "user_0", "time")
np.testing.assert_array_equal(da.values, np.moveaxis(raw[0, 0, 0], 0, -1))
np.testing.assert_array_equal(da.values, np.moveaxis(multi[:][0, 0, 0], 0, -1))
```

An imaging file (series 8's grid) keeps its spatial axes and carries the file's affine.
The reader and `MRSISeries` store the 16 values in row-major order so the attribute fits in
netCDF. Reshape it to get the original matrix back.

```{code-cell} ipython3
mrsi_path = DATA_FOLDER / "ExamHeVo18anon" / "Series8" / "Series8_fids.nii.gz"
mrsi = read_nifti_mrs(mrsi_path)
affine = np.asarray(mrsi.attrs["affine"]).reshape(4, 4)
print(mrsi.dims, mrsi.shape, np.round(affine[0], 2))
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: MRSI grid equals MRSISeries.fids
from mnutils.GESeries import MRSISeries

_s8 = MRSISeries(DATA_FOLDER, 8)
assert mrsi.dims == _s8.fids.dims
np.testing.assert_allclose(mrsi.values, _s8.fids.values, atol=1e-12)
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: real FIDs and spectra keep their data, coordinates and geometry through netCDF.
import xarray as xr

def _round_trip(array):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "series.nc"
        array.real.to_netcdf(path, engine="scipy")
        restored = xr.load_dataarray(path, engine="scipy")
    xr.testing.assert_identical(restored, array.real)
    return restored.attrs

np.testing.assert_array_equal(_round_trip(series.fids)["affine"], nib.load(nii_path).affine.ravel())
_round_trip(series.spec)  # The single-voxel .mat spectrum has no affine.
np.testing.assert_array_equal(_round_trip(mrsi)["affine"], nib.load(mrsi_path).affine.ravel())
for array in (_s8.spec, _s8.fids):
    attrs = _round_trip(array)
    np.testing.assert_array_equal(attrs["affine"], _s8.RAW_exp.affine.ravel())
    assert tuple(attrs["orientation"]) == _s8.RAW_exp.orientation
```

A file holding a single FID may have no `DIM_DYN` at all. `series.fids` still gives it an
`averages` dimension, of length 1, so code that averages or selects over it keeps working:

```{code-cell} ipython3
import shutil

single_data = Path(tempfile.mkdtemp()) / "data"
shutil.copytree(DATA_FOLDER, single_data)
one = gen_nifti_mrs(raw[..., 0, 0, 0], 2e-4, 19.612, "2H")
one.save(single_data / "ExamHeVo18anon" / "Series6" / "Series6_raw_fids.nii.gz")

single = MRSSeries(single_data, 6).fids
print(single.dims, single.shape)
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: a file without DIM_DYN still has a length-1 averages dim
assert single.dims == ("averages", "time")
assert single.shape == (1, 64)
np.testing.assert_array_equal(single.values[0], raw[0, 0, 0, :, 0, 0, 0])
```

(nifti-mrs-reader-missing)=
## 4. What if the series has no NIfTI-MRS file yet?

> **I only have the scan archive. What does `series.fids` do?**

It stops and names the file it wanted, because decoding an archive is the converter's job, not
MNUtils's:

```{code-cell} ipython3
import shutil
import tempfile
from pathlib import Path

work = Path(tempfile.mkdtemp())
missing_data = work / "data"
shutil.copytree(DATA_FOLDER, missing_data)
missing_series_dir = missing_data / "ExamHeVo18anon" / "Series6"
(missing_series_dir / "Series6_raw_fids.nii.gz").unlink()

try:
    MRSSeries(missing_data, 6).fids
except FileNotFoundError as err:
    missing = str(err)
print(missing)
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: a missing file is named, with the conversion hint
assert "Series6_raw_fids.nii.gz" in missing
```

(nifti-mrs-reader-fail)=
## 5. What if the file is incomplete?

A reader that guesses a spectrometer frequency would put every peak at the wrong ppm without a
sound. So the two keys the standard requires are checked, and a missing one stops the load:

```{code-cell} ipython3
import json

img = nib.load(nii_path)
meta = json.loads(bytes(img.header.extensions[0].get_content()))
del meta["SpectrometerFrequency"]
img.header.extensions.clear()
img.header.extensions.append(nib.nifti1.Nifti1Extension(44, json.dumps(meta).encode()))
nib.save(img, tmp / "broken.nii.gz")

try:
    read_nifti_mrs(tmp / "broken.nii.gz")
except ValueError as err:
    message = str(err)
print(message)
```

```{code-cell} ipython3
:tags: [remove-cell]

# STRICT TESTS: a missing required key fails loudly and names the key
assert "SpectrometerFrequency" in message
```
