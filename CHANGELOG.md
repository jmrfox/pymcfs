# Changelog

All notable changes to pymcfs are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Until 1.0, minor versions may
change the public API.

## [Unreleased]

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
