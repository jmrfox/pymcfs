# Meshes and validation

MCFS expects a **closed, manifold triangle mesh** with a single connected
component. Coordinates are **not** normalized — the skeleton stays in the
input frame. Remesh thresholds (e.g. `min_edge_length`) scale with the
bounding-box diagonal, so large-coordinate meshes work without hand-tuning.

## Requirements

| Check | Default |
|-------|---------|
| Triangular faces `(m, 3)`, vertices `(n, 3)` | required |
| Non-empty | required |
| Exactly one connected component | required |
| Watertight (no boundary edges) | required when `validate=True` |
| Faces point outward (positive volume) | flipped on a copy if not, with a warning |

`skeletonize` / the driver run validation by default (`validate=True`).
When validation fails because the mesh is not closed, the error says how many
open edges (holes or gaps) or over-shared edges it found.

## Inside-out meshes

A closed mesh whose triangles all face inward has negative volume. This is a
common export mistake, and it used to give an almost empty skeleton. MCFS
looks for its centre-line targets on the side the faces point to, so on an
inside-out mesh it looked outside.

`validate_mcfs_mesh` now detects this and returns a **flipped copy** with a
`UserWarning`; your own mesh object is not changed. `skeletonize` uses the
flipped copy and records a note in `Skeleton.notes`. `pymcfs check` reports
the mesh as usable with a warning. Fix the source file to silence it.

## Validate and repair

```python
from pymcfs import validate_mcfs_mesh, load_and_repair

# Soft-validate → repair → re-validate (path or Trimesh)
mesh = load_and_repair("mesh.obj")

# Or check a mesh you already hold
mesh = validate_mcfs_mesh(mesh)  # raises ValueError on failure
```

`validate_mcfs_mesh` returns the mesh to use (normally the same object, or a
flipped copy, see above), so write `mesh = validate_mcfs_mesh(mesh)`.

`load_and_repair` loads with `process=False`, validates, and **only repairs
when needed**. Already-watertight MCFS inputs are returned unchanged.
`repair_mesh` never runs proximity vertex welding (`Trimesh.process` /
`merge_vertices`), which can create non-manifold edges at pinch/contact
seams. Prefer fixing the source mesh when possible.

## STL and other triangle soups

STL files store each triangle with its own copy of its three corners, so on
loading no two triangles share a vertex and the mesh looks like a thousand
separate pieces. When a file loaded by `MeshManager.load_mesh` (and so by
`load_and_repair` and the `pymcfs` command) is not closed, pymcfs joins
corners whose coordinates are **exactly identical**, bit for bit. It keeps the
result only if no edge ends up shared by more than two triangles. Separate
parts that merely touch along an edge or a face are therefore not glued
together; their exact-match corners would create such an edge. Corners that
are only *close* are never joined.

## MeshManager (optional)

```python
from pymcfs import MeshManager, example_mesh

mgr = MeshManager()
mgr.load_mesh("mesh.obj", validate_mcfs=False)
mesh = mgr.repair_mesh()
validate_mcfs_mesh(mesh)

# Synthetic closed shape for smoke tests
cyl = example_mesh("cylinder")
```

Most application code only needs `trimesh` + `load_and_repair` /
`skeletonize`. Treat `MeshManager` as optional utilities.

## Coordinate frame

There is no built-in normalize → skeletonize → rescale path. Pass meshes in
the units your application already uses; exported polylines and `.cg` files
match that frame.

Meshes far from the origin (for example microscopy meshes that keep scanner
coordinates) are fine. Internally the driver works on positions relative to
the mesh's bounding-box centre, so a mesh moved by 100,000 units gives the same
skeleton, moved by the same amount. The driver's `V` and `poles`, the
contracted mesh and the skeleton all stay in your coordinates.

## Warnings and `Skeleton.notes`

Some problems don't stop a run but can make the skeleton wrong. Each one
raises a warning (`UserWarning` for the input mesh, `RuntimeWarning` for the
run) and is recorded as a plain-language note in `Skeleton.notes`, which is
empty for a clean run:

- the input mesh faced inward and was flipped on a copy;
- fewer than 10% of the medial (centre-line) targets lie inside the mesh, so
  the surface gets almost no pull toward its centre;
- the medial targets could not be computed, so the run had no centre-line
  pull at all;
- the inside test failed, so the targets it could not check got no pull.

When one of the last two (a fallback) happens in a run that otherwise
converges, `Skeleton.stop_reason` is `"converged_with_fallback"` instead of
`"converged"`, and the `pymcfs` command prints "converged with a fallback".
`Skeleton.converged` is still True, because the contraction finished. Code
that checks `stop_reason == "converged"` should accept
`"converged_with_fallback"` too, or check `skel.converged`. For the first two
notes `stop_reason` stays `"converged"`, so check `notes` as well before
trusting a result.
