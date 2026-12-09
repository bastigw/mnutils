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
dependency on the decoder. Conversion happens before MNUtils, with `readarchive` (raw archives)
and `raw2nii` (reconstructed `.mat`), and the NIfTI-MRS file is what gets shared.
:::

(diary-readarchive-shape)=
## Where the work happens

```{mermaid}
flowchart LR
    A["<span style='font-family:monospace'>ScanArchive*.h5</span>"] -->|"<span style='font-family:monospace'>readarchive</span>"| N["NIfTI-MRS<br>(raw FIDs)"]
    M["<span style='font-family:monospace'>ScanArchive*.mat</span>"] -->|"<span style='font-family:monospace'>raw2nii</span>"| R["NIfTI-MRS<br>(reconstructed)"]
    N --> L["MNUtils reader"]
    R --> L
    L --> X["<span style='font-family:monospace'>xr.DataArray</span>"]
```

The converters live in their own repositories and stay private for now. Un-chopping and
conjugation move into the converter, because a vendor-neutral file cannot leave them to the
reader. The reader is one module with no `GESeries` imports, so it can later move to `xmris`
unchanged; it is built here first so its behaviour is tested against the existing `.mat` path.

| | Before | After |
|---|---|---|
| Decode a raw archive | MATLAB, `matlabengine`, Orchestra | `readarchive`, outside MNUtils |
| `series.fids` reads | `SeriesN_raw_fids.h5` | NIfTI-MRS |
| `mnutils.matlab` | public module | removed (breaking) |

:::{warning}
This branch moves only the raw FIDs. A series' header and spectra still come from the reconstructed
`ScanArchive*.mat`. Replacing that with `raw2nii` output is the same idea applied to the rest of
`GESeries`, and the long-term aim is to base MNUtils on the NIfTI and NIfTI-MRS standards, not GE.
:::

:::{dropdown} Why not depend on `readarchive` and keep reading archives?
The wheel is private and not on any index, so a declared dependency would break `uv lock` for
everyone without access, and a plain install is removed again by `uv sync`. It would also leave
MNUtils knowing GE's archive format. A file survives all of that.
:::

:::{dropdown} Why not put the reader in `xmris` straight away?
It is the intended home. Building it here first lets it be checked against the `.mat` path with
MNUtils's synthetic fixtures before anything is published upstream.
:::

:::{attention} Assumptions to verify
- `readarchive` can write a complete file: it decodes about a dozen header fields today, not the
  frequency, nucleus, spectral width and chop flag a NIfTI-MRS file needs. Briefs are in both
  repositories.
- `raw2nii` and `readarchive` agree on shared header keys for one series. MNUtils reads bandwidth
  from `rdb_hdr.user0`, `raw2nii` from `rdb_hdr.spectral_width`; the gain fields and inversion time
  also come from different header fields.
- The reader's output matches `series.fids` on the synthetic fixtures, with `nifti-mrs` (FSL) as
  the test oracle.
- Existing `SeriesN_raw_fids.h5` caches keep working through a small `.h5` fallback for one
  release.
- Nobody imports `mnutils.matlab` for their own MATLAB calls.
:::
