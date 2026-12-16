# Changelog

All notable changes to pymcfs are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Until 1.0, minor versions may
change the public API.

## [Unreleased]

### Fixed

- Meshes far from the origin: the contraction now works on positions relative
  to the mesh centre, so a mesh moved by 1,000 or 1,000,000 units gives the
  same skeleton moved by the same amount. Before, it stopped early on the
  remesh-growth limit and gave a distorted skeleton. Outputs stay in the
  input's coordinates.
- Inside-out meshes (faces pointing inward, negative volume): validation now
  flips them on a copy with a `UserWarning`, instead of silently producing an
  almost empty skeleton marked as converged. `pymcfs check` reports them.
- STL files: when a loaded mesh is not closed, corners with exactly identical
  coordinates are joined (never merely close ones, and never in a way that
  glues touching parts), so STL input works. The "must be watertight" error
  now says whether the mesh has open edges or over-shared edges.
- `pymcfs` command: a failure on one file (unreadable input, a write error, or
  any unexpected error) is reported and the batch continues, exiting with
  code 1 at the end. `--max-iterations` must be at least 1. Missing, empty and
  unparsable files get plain messages. `check` prints problems to standard
  error, like `skeletonize`.
- If computing the medial targets fails, the driver no longer overwrites the
  caller's `medial_weight`.
- If the inside test fails, the targets it could not check now get no medial
  pull (they were treated as inside, which switched gating off).

### Added

- `Skeleton.notes`: plain-language notes on problems that did not stop the
  run (flipped input, almost all medial targets outside, a failed
  medial-target computation or inside test). Each is also raised as a warning;
  these used to be log messages only.
- `Skeleton.stop_reason` (and the driver's) has a new value,
  `"converged_with_fallback"`: the run converged, but the medial-target
  computation or the inside test failed and a fallback was used.
  `Skeleton.converged` is True for it. Code that checks for exactly
  `"converged"` should also accept `"converged_with_fallback"`, or use
  `converged`.

### Docs

- Quick start notes the one-off Numba compile on first run.
- CHOLMOD is described as an optional speed-up (the solve is about 3% of run
  time).

### Changed

- The `cholmod` extra now skips scikit-sparse on native Windows, where it has
  no prebuilt wheel and failed to build. `pip install "pymcfs[cholmod,viz]"`
  now succeeds on Windows and pymcfs uses SciPy SuperLU there, as it already
  did whenever scikit-sparse was missing.

### Documentation

- README and install docs state that pymcfs requires Python 3.12 or newer.
- Install guidance is split by platform: `pymcfs[cholmod,viz]` on Linux,
  macOS and WSL (needs SuiteSparse), `pymcfs[viz]` on native Windows. CHOLMOD
  is described as an optional speed-up.

## [0.1.0]

First release on PyPI.

### Added

- `skeletonize`: curve skeletons of closed triangle meshes by mean-curvature
  flow (Tagliasacchi et al. 2012), with Voronoi-pole guidance, remeshing during
  contraction, and a refine phase (prune exterior tips, short leaves and thick
  hubs; optional tip extension; uniform or junctions-only resampling).
- Weight profiles `robust` (default), `starlab` and `auto` (weights proposed
  from the mesh), and an optional parameter search scored by skeleton quality.
- Mesh loading, validation and repair (`load_and_repair`,
  `validate_mcfs_mesh`), including a warning for very coarsely sampled meshes.
- `Skeleton.converged` and `Skeleton.stop_reason`, and a `RuntimeWarning`
  when contraction stops on a time, iteration or growth limit before
  converging. No time limit by default.
- Output as Starlab curve graphs (`.cg`) or polyline text; Plotly and
  Matplotlib plotting with the `viz` extra.
- Optional CHOLMOD solver (`cholmod` extra), with a warning and SuperLU
  fallback if it fails.
- `pymcfs` command: `pymcfs skeletonize` and `pymcfs check`.
- Type hints shipped with the package (`py.typed`).
- Works with numpy 1.26+, scipy 1.11.2+, numba 0.59+, networkx 3.2+,
  trimesh 4.0+ and rtree 1.1+ (tested in CI with the oldest of each).
- `pymcfs.experimental`: parameter proposals (`profile="auto"`), parameter
  search, quality scoring and the settings objects. These work and are tested
  but may change in any release before 1.0.

[Unreleased]: https://github.com/jmrfox/pymcfs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jmrfox/pymcfs/releases/tag/v0.1.0
