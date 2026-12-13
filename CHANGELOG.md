# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the project is on 1.x, a minor release may contain breaking changes; these are listed under
*Changed (breaking)*.

## [Unreleased]

### Changed (breaking)

- `read_nifti_mrs` and `MRSISeries` now store `attrs["affine"]` as 16 row-major values so real
  FIDs and spectra can be saved to netCDF. Use `np.asarray(array.attrs["affine"]).reshape(4, 4)`
  to recover the matrix. `MRSISeries` stores `attrs["orientation"]` as a string such as `"LPS"`.
  Use `tuple(array.attrs["orientation"])` to recover the axis codes
  ([#97](https://github.com/bastigw/mnutils/issues/97)).
- `mnutils.matlab` and the `matlabengine` requirement are removed. `series.fids` and
  `load_raw_fids` now read `SeriesN_raw_fids.nii.gz` (NIfTI-MRS, via `read_nifti_mrs`) instead of
  decoding a scan archive; `load_raw_fids` takes no `load_most_recent`/`force_override` and
  returns an `xr.DataArray`. There is no fallback to the old `SeriesN_raw_fids.h5` cache: a
  series without the NIfTI-MRS file raises `FileNotFoundError` naming it. Convert raw archives to
  NIfTI-MRS before loading.

## [1.3.0] - 2026-11-03

### Changed (breaking)

- `mnutils.fitting` (and `mnutils.fitting.AMARES`) is removed. Fitting goes through
  [`xmris`](https://github.com/andrewendlinger/xmris) `fit_amares`; `MRSSeries.fit_average_fid`,
  `MRSWashinSeries.fit_grouped_by_duration`, `MRSISeries.fit_single_voxel` and
  `MRSISeries.fit_all_voxels` now take `prior_knowledge` (a mapping, DataFrame or CSV path) instead
  of `init_params`/`fit_params`, and return the `xmris` `xr.Dataset`. `fit_all_voxels` stores it as
  `fit_results` and no longer writes an HDF5 file or returns bad-fit ids; `goodness_of_fit_maps` now
  holds `residual_rms` and `fit_status`. `filter_by_ppm` and the `extract_from_fit_results` /
  `save_extracted_results` helpers are gone
  ([#80](https://github.com/bastigw/mnutils/issues/80)).
- Exams no longer print the series overview table on creation; pass `show_overview=True` to get it
  back ([#83](https://github.com/bastigw/mnutils/issues/83)).

## [1.2.5] - 2026-10-22

### Fixed

- `mnutils.fitting.AMARES` no longer raises `RecursionError` on first access; the lazy import now
  loads the submodule with `importlib.import_module`
  ([#75](https://github.com/bastigw/mnutils/issues/75)).

## [1.2.4] - 2026-10-21

### Changed (breaking)

- MNUtils reads NIfTI only. Series are identified from the files, never from folder names: images by
  the `SeriesNumber`/`SeriesDescription` in their dcm2niix JSON sidecar, raw data by the `.mat`
  header's `se_desc`. Convert DICOMs once beforehand with
  `dcm2niix -b y -z y -f %s_%d -o <series folder> <series folder>`.
- `ExamBase.exam_overview` has `Has NIfTI` and `Description` columns instead of `Has DICOM` and
  `Folder Name`; series types are matched case-insensitively with spaces read as underscores.
- When a series folder holds several `ScanArchive*.mat` files, the plain archive wins, else the one
  with the shortest suffix, and a warning names the pick. Several NIfTI + sidecar pairs per series
  resolve to the lowest file name, with a warning.
- `mnutils.testing.build_fake_exam` writes sidecars and realistic `se_desc` values.

### Added

- `RawMRISeries` loads without a `.mat` archive: it warns, sets `mat_path=None`, exposes
  `has_mat`, and raises a `FileNotFoundError` when `.mat` data is used. `mat_path` is now a real
  override ([#73](https://github.com/bastigw/mnutils/issues/73)).
- `file_helpers.index_nifti_series`, `get_all_nifti_series_ids` and `get_mat_archives`.

### Removed

- `get_dicom_folder`, `get_all_dicom_series_ids`, the `convert_dicoms=` arguments, the implicit
  dcm2niix run in `MRISeries`, and the `dcm2niiw` dependency. A missing NIfTI raises a
  `FileNotFoundError` naming the dcm2niix command (`MRISeries` logs it as a warning and loads
  without an image).

## [1.2.3] - 2026-08-26

### Added

- `display_images` accepts `zooms=(row, col)` to render panels at physical voxel spacing instead of
  pixel count; `NiiBase.display()` passes it automatically
  ([#35](https://github.com/bastigw/mnutils/issues/35)).
- `utils.nifti.get_display_zooms`, and `get_display_affine` now also accepts `display_plane` directly.
- `docs/nifti/synthetic_dataset_gallery.md`, which checks every synthetic fixture's affine against its
  own ground truth.

### Fixed

- `get_all_dicom_series_ids` derives the gap-check range from the series that are actually `<= 99` and
  ends at the highest one present, so an exam containing a reformat series `>= 100` no longer reports
  every free ID up to 99 as missing. Also fixes an `IndexError` on an empty data folder
  ([#34](https://github.com/bastigw/mnutils/issues/34)).
- `create_MRSI_affine` applied a resize shift *and* an extra half-blocky-voxel shift; the interpolated
  pseudo image's affine was therefore offset by half a native voxel in x/y, visible as a posterior/right
  shift when overlaid on a T1.
- `NiiBase.with_new_data()` no longer force-reorients to `("P", "L", "S")`, which silently decoupled the
  array data from the affine it was paired with.
- Anisotropic voxels render stretched to their physical shape in the HTML image grid instead of square.

## [1.2.2] - 2026-08-25

### Fixed

- `get_all_dicom_series_ids` no longer treats reformat/resave series IDs (`>= 100`, e.g. 500/501,
  650/651, 40003) as gaps; only gaps within the dense protocol-step range are logged as errors
  ([#34](https://github.com/bastigw/mnutils/issues/34)).

## [1.2.1] - 2026-08-25

### Added

- Fast raster engine for `overlay_image_data_on_T1`: overlays are composited at pixel level
  instead of drawn as per-voxel patches, so large MRSI grids render in a fraction of the time
  ([#36](https://github.com/bastigw/mnutils/issues/36)).

### Changed

- README documents installing MNUtils from PyPI rather than from a git URL.
- Dev-tooling dependencies bumped (`dev-tools` group).

## [1.2.0] - 2026-08-20

First release published to PyPI.

### Added

- `display_images` HTML slice viewer and an interactive MRSI inspector, rendered self-contained via PIL.
- GitHub Actions CI: docs style check, lint, bare-install smoke test, matrix tests, and PyPI publish on tag.
- `[project.urls]` (Homepage, Documentation, Repository, Issues).

### Changed

- Spectra plotting now takes a `DataArray` as its primary input.
- Fitting delegated to [`xmris`](https://github.com/andrewendlinger/xmris) (`xmris[fitting]`, wrapping pyAMARES) instead of reimplemented locally.

### Fixed

- `display_images` HTML viewer slider staying inline past 100 slices.
- Plotting falls back to system sans-serif fonts when Arial is unavailable.
- Packaged sdist/wheel no longer ships the local `.ruff_cache` lint cache.

[Unreleased]: https://github.com/bastigw/mnutils/compare/v1.2.5...HEAD
[1.2.5]: https://github.com/bastigw/mnutils/compare/v1.2.4...v1.2.5
[1.2.4]: https://github.com/bastigw/mnutils/compare/v1.2.3...v1.2.4
[1.2.3]: https://github.com/bastigw/mnutils/releases/tag/v1.2.3
[1.2.2]: https://github.com/bastigw/mnutils/releases/tag/v1.2.2
[1.2.1]: https://github.com/bastigw/mnutils/releases/tag/v1.2.1
[1.2.0]: https://github.com/bastigw/mnutils/releases/tag/v1.2.0
