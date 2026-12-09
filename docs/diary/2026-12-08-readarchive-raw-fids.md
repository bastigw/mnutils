(diary-readarchive)=
# Reading a raw FID should not take a MATLAB licence

<span style="color: gray; font-size: 0.9em;">Last edited: 2026-12-08</span>

To get the raw FIDs of one series, MNUtils starts MATLAB, needs a `matlabengine` release that
matches it, puts two unpublished code trees on its path and loads GE's Orchestra SDK. All of that
decodes one `ScanArchive*.h5` file. Any link missing, and `series.fids` fails.

:::{important}
`load_raw_fids` decodes archives with `readarchive`, a privately distributed Rust reader, and the
MATLAB path is removed rather than kept as a fallback.
:::

(diary-readarchive-shape)=
## What happens on `series.fids`

```{mermaid}
flowchart TD
    A["<span style='font-family:monospace'>series.fids</span>"] --> B{"cached<br><span style='font-family:monospace'>SeriesN_raw_fids.h5</span>?"}
    B -- "yes" --> C["read the cache"]
    B -- "no" --> D{"<span style='font-family:monospace'>readarchive</span> installed?"}
    D -- "yes" --> E["decode the archive,<br>write the cache"]
    D -- "no" --> F["<span style='font-family:monospace'>ImportError</span>:<br>ask the maintainer for the wheel"]
```

The cache keeps its name and layout, so series already decoded through MATLAB load as before,
with or without the reader.

`readarchive` is not a declared dependency. A collaborator asks the maintainer for the wheel and
installs it into their own environment:

```bash
uv pip install readarchive-<version>-<platform>.whl
```

Everything else in MNUtils works without it.

| Needed for | Before | After |
|---|---|---|
| Decoding a raw archive | MATLAB, `matlabengine`, Orchestra, two MATLAB code trees | the `readarchive` wheel |
| `mnutils.matlab` | public module | removed (breaking) |
| Reconstructed `ScanArchive*.mat` | required | still required |

:::{warning}
This does not remove MATLAB from the whole workflow. The reconstructed `.mat` files, which supply
each series' header and spectra, are still produced by MATLAB outside MNUtils.
:::

:::{dropdown} Why not keep MATLAB as a fallback?
It would help anyone who has the MATLAB setup but no wheel. It would also keep every dependency
listed above in the project, with two decoders to keep in agreement.
:::

:::{dropdown} Why not declare `readarchive` in `pyproject.toml`?
The wheel is not on any index. A declared dependency, even an optional one pointing at a local
path, has to be resolved into `uv.lock`, which would break installation for everyone who does not
have the file.
:::

:::{attention} Assumptions to verify
- The reader returns the same values as MATLAB. It matched the stored MATLAB reference arrays on
  nine archives; shape and values through `series.fids` itself are not yet checked.
- Its limits are acceptable: Linux only as currently built; multi-slice data, `nphases > 1` and
  header revisions other than 30.0 and 26.002 are refused.
- Nobody imports `mnutils.matlab` for their own MATLAB calls.
- `uv sync` removes packages it does not know about, so the wheel has to be reinstalled after it,
  unless run with `--inexact`.
:::
