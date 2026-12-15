# pymcfs

[![Documentation](https://readthedocs.org/projects/pymcfs/badge/?version=latest)](https://pymcfs.readthedocs.io/en/latest/)
[![PyPI version](https://img.shields.io/pypi/v/pymcfs)](https://pypi.org/project/pymcfs/)

Mean-curvature flow skeletonization (MCFS) of closed 3D triangle meshes in Python.
Inspired by CGAL Triangulated Surface Mesh Skeletonization and Tagliasacchi et al.
(SGP 2012). Use it as a Python library or from the `pymcfs` command line.

**Version 0.1.0** — early preview; the API may change before version 1.0.

**Branches:** `main` is the full tree (including research/dev). The public
`release` branch is auto-synced from `main` without those trees.

**Docs:** [pymcfs.readthedocs.io](https://pymcfs.readthedocs.io/en/latest/)
(or locally: `uv sync --group docs && uv run mkdocs serve`).

## Install

Requires Python 3.12 or newer.

```bash
pip install pymcfs
```

Optional extras:

```bash
# Linux, macOS or WSL: CHOLMOD speed-up plus plotting
# (needs the SuiteSparse library first, e.g. `sudo apt install libsuitesparse-dev`)
pip install "pymcfs[cholmod,viz]"

# Native Windows: plotting only
pip install "pymcfs[viz]"
```

The `cholmod` extra is an optional speed-up for large meshes. Without it,
pymcfs uses SciPy's built-in solver and gives the same results. On native
Windows the `cholmod` extra installs nothing (scikit-sparse has no Windows
build); use WSL if you want CHOLMOD on a Windows machine.

From a checkout of this repo, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                       # core
uv sync --extra cholmod       # CHOLMOD (Linux/macOS/WSL)
uv sync --extra viz           # plotly / matplotlib
uv sync --group docs          # mkdocs + API autodoc
```

## Quick start

```python
from pymcfs import load_and_repair, skeletonize

mesh = load_and_repair("mesh.obj")
skel = skeletonize(mesh)                    # robust defaults
# skel = skeletonize(mesh, profile="auto")  # mesh-conditioned weights
skel.write_polylines("skeleton.polylines.txt")
```

Or from the command line:

```bash
pymcfs check mesh.obj              # is it usable as input?
pymcfs skeletonize mesh.obj        # writes mesh_skeleton.cg
pymcfs skeletonize meshes/*.obj --output-dir skeletons/ --profile auto
```

Input meshes should be closed and watertight. Defaults already run a refine phase
(prune exterior tips, short leaves, and thick hubs). Use `profile="auto"` to
propose contraction weights from mesh shape.

## Profiles

| Profile | `attraction_weight` | `medial_weight` | Gate poles | Use |
|---------|---------------------|-----------------|------------|-----|
| `robust` (default) | 0.5 | 5.0 | yes | Complex tubular meshes |
| `starlab` | 0.1 | 0.2 | no | Starlab parity |
| `auto` | from mesh | from mesh | yes | Proposed (`branching="sparse"` by default) |

`attraction_weight` resists moving vertices from their current positions;
`medial_weight` pulls toward interior centerline targets (medial poles).

Coordinates are **not** normalized. See the docs for parameter proposals, quality
scoring, CHOLMOD warnings, and Embree caveats.

## Tests

```bash
uv run pytest -m "not e2e" -q
uv run pytest -m e2e -q
uv run mkdocs build --strict
```

## Documentation site

```bash
uv sync --group docs
uv run mkdocs serve    # http://127.0.0.1:8000
uv run mkdocs build    # site/ (gitignored)
```
