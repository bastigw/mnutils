(diary-readarchive)=
# Raw FIDs should arrive as NIfTI-MRS, not through MATLAB

<span style="color: gray; font-size: 0.9em;">Last edited: 2026-12-09</span>

To get the raw FIDs of one series, MNUtils starts MATLAB, needs a `matlabengine` release that
matches it, puts two unpublished code trees on its path and loads GE's Orchestra SDK. All of that
decodes one `ScanArchive*.h5` file, and the result is a GE-specific array that MNUtils then
un-chops and conjugates itself. A collaborator who only wants to analyse the FIDs needs none of
this, and nothing in it is vendor-neutral.

:::{important}
MNUtils loads NIfTI-MRS files and nothing else for raw FIDs: there is no MATLAB path and no
archive decoder inside MNUtils. Conversion happens before MNUtils, and the NIfTI-MRS file is what
gets shared. `series.fids` reads `SeriesN_raw_fids.nii.gz` from the series folder.
:::

(diary-readarchive-shape)=
## Where the work happens

```{mermaid}
flowchart LR
    A["<span style='font-family:monospace'>ScanArchive*.h5</span>"] -->|"converter, outside MNUtils"| N["NIfTI-MRS<br>(raw FIDs)"]
    N --> L["MNUtils reader"]
    L --> X["<span style='font-family:monospace'>xr.DataArray</span>"]
```

Decoding the archive moves out of MNUtils entirely. What stays is the reader,
[`read_nifti_mrs()`](#mnutils.utils.nifti_mrs.read_nifti_mrs): one module with no `GESeries`
imports, so it can later move to `xmris` unchanged. It is built here first so its behaviour is
tested against `nifti-mrs` (FSL), the standard's reference library, and against the synthetic
fixtures MNUtils already has.

(diary-readarchive-conjugate)=
### Who conjugates, and who un-chops

The old path un-chopped and conjugated the GE array inside MNUtils. A vendor-neutral file cannot
leave that to the reader, so the work is split by what the standard says. NIfTI-MRS stores the
complex conjugate of the convention `xmris` uses, and the `nifti-mrs` library conjugates on
read; `read_nifti_mrs()` does the same, once, and nothing else. The file holds the raw data
un-chopped and unconjugated, so in memory `series.fids` is the same array as before (conjugate of
the un-chopped raw data). There is no chop handling and no conjugate left in MNUtils on this path.

| | Before | After |
|---|---|---|
| Decode a raw archive | MATLAB, `matlabengine`, Orchestra | a converter, outside MNUtils |
| `series.fids` reads | `SeriesN_raw_fids.h5` | `SeriesN_raw_fids.nii.gz` (NIfTI-MRS) |
| Legacy `SeriesN_raw_fids.h5` | the only cache | no longer read |
| No raw-FID file at all | MATLAB started | `FileNotFoundError` naming the expected file |
| `mnutils.matlab`, `matlabengine` | public module, user-installed | removed (breaking) |

:::{warning}
This branch moves only the raw FIDs. A series' header and spectra still come from the reconstructed
`ScanArchive*.mat`. Replacing that with NIfTI-MRS is the same idea applied to the rest of
`GESeries`, and the long-term aim is to base MNUtils on the NIfTI and NIfTI-MRS standards, not GE.
:::

:::{dropdown} Why not keep decoding archives inside MNUtils?
Any decoder would be a dependency MNUtils cannot declare: it is private and not on an index, so
it would break `uv lock` for everyone without access, and a plain install is removed again by
`uv sync`. It would also leave MNUtils knowing GE's archive format. A file survives all of that.
:::

:::{dropdown} Why not put the reader in `xmris` straight away?
It is the intended home. Building it here first lets it be checked against the `.mat` path with
MNUtils's synthetic fixtures before anything is published upstream.
:::

:::{dropdown} Why there is no fallback to the old `.h5` cache
A fallback keeps the old maths alive in MNUtils and hides a missing conversion: results would
come back, just from a path nobody tests any more. Failing with the expected file name is the
cheaper mistake to make, and the fix (convert the series once) is the same either way. Converting
is meant to be automatic outside MNUtils, so the error should be rare.
:::

:::{dropdown} What changed for callers
`load_raw_fids` now takes `(DATA_FOLDER, series_id)` and returns `(xr.DataArray, Path)`;
`load_most_recent` and `force_override` went with the archive decoding. `mnutils.matlab` is
removed outright; anyone importing it for their own MATLAB calls has to bring their own
`matlabengine`. This is a breaking change and is noted in the changelog and README.
:::

The reading side is described and tested in [Reading raw FIDs from a NIfTI-MRS file](#nifti-mrs-reader).
