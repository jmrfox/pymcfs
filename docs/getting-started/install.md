# Install

Requires **Python 3.12 or newer**. On older Pythons, pip and uv refuse with a
generic "no matching distribution" or "unsatisfiable requirements" error.

## Library install

Install the latest release from PyPI:

```bash
pip install pymcfs
```

Recommended extras depend on your platform.

**Linux, macOS or WSL** (CHOLMOD speed-up plus plotting; needs SuiteSparse first):

```bash
sudo apt install libsuitesparse-dev   # or: brew install suite-sparse
pip install "pymcfs[cholmod,viz]"
```

**Native Windows** (plotting only):

```bash
pip install "pymcfs[viz]"
```

scikit-sparse (which provides CHOLMOD) has no Windows build, so the `cholmod`
extra installs nothing on Windows. Everything still works; the contraction
solves use SciPy's SuperLU instead. Use WSL if you want CHOLMOD.

For development from a checkout, use [uv](https://docs.astral.sh/uv/):

```bash
uv sync                         # core
uv sync --extra cholmod         # Linux/macOS/WSL only
uv sync --extra viz             # plotly / matplotlib
uv sync --extra embree          # optional fast_gating
```

To install from a local checkout instead, run `pip install .` there.

Runtime dependencies: `numpy`, `scipy`, `trimesh`, `networkx`, `numba`, `rtree`.

## Optional speed-up: CHOLMOD

CHOLMOD makes the contraction solves faster on large meshes. It is optional:
without it pymcfs falls back to SciPy's SuperLU solver with the same results.
The solve is a small part of the run time (about 3% on a 12,000-vertex test
mesh, where most time goes to the point-in-mesh test), so you lose little
without it.
It needs the SuiteSparse system library, so it is available on Linux, macOS and
WSL but not on native Windows (where the `cholmod` extra is a no-op):

```bash
sudo apt install libsuitesparse-dev
pip install "pymcfs[cholmod]"
# or: uv sync --extra cholmod
```

Pass `use_cholmod=True|False|None` on `skeletonize` / `contract_mesh` / the driver
(`None` = use CHOLMOD when importable).

!!! note "Nearly singular warning"
    CHOLMOD may report `rcond ~ 1e-15`. Pinned vertices use
    `attraction_weight = 1/pinned_attraction_floor` (≈`1e7`), so `AᵀA`
    diagonals reach `1e14`. Expected conditioning noise, not a failed solve.

## Optional extras

| Extra | Install | Purpose |
|-------|---------|---------|
| `cholmod` | `pip install "pymcfs[cholmod]"` | SuiteSparse CHOLMOD via scikit-sparse (Linux/macOS/WSL; no-op on Windows) |
| `viz` | `pip install "pymcfs[viz]"` | plotly / matplotlib for plot helpers |
| `embree` | `pip install "pymcfs[embree]"` | Fast pole gating with `fast_gating=True` |

!!! warning "Embree / float32"
    Embree traces in single precision. Only enable `fast_gating=True` for
    unit-ish meshes near the origin. Large-coordinate meshes (e.g. µm-scale
    surfaces far from the origin) need the default exact float64 gating path.

## Contributors

```bash
uv sync --group docs    # mkdocs + API autodoc
uv sync --group dev     # pytest and related tooling
```
