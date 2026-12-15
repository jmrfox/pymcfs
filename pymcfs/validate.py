"""Validate (and optionally load/repair) meshes before MCFS contraction."""
from __future__ import annotations

import warnings

import logging
from typing import Any

import numpy as np
import trimesh as tm

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: Note recorded on a skeleton whose input mesh was flipped by validation.
FLIPPED_NOTE = (
    "input mesh faces pointed inward (negative volume); its triangles were "
    "flipped on a copy before skeletonizing"
)


def validate_mcfs_mesh(mesh: tm.Trimesh, *, require_watertight: bool = True) -> tm.Trimesh:
    """Ensure ``mesh`` meets MCFS input preconditions.

    Always requires a non-empty triangle mesh with exactly one connected
    component. When ``require_watertight`` is True (default), also requires a
    closed watertight surface with no boundary edges.

    Also warns (``UserWarning``) when the mesh is too coarse for MCFS to work
    well; see :func:`check_mcfs_sampling`.

    A closed mesh whose faces point inward (negative volume, a common export
    mistake) is not rejected: a flipped copy is returned instead, with a
    ``UserWarning``. ``mesh`` itself is never changed.

    Parameters
    ----------
    mesh :
        Input ``trimesh.Trimesh``.
    require_watertight :
        If True (default), enforce watertightness and zero boundary edges.
        Set False when loading a mesh that will be repaired first.

    Returns
    -------
    trimesh.Trimesh
        The same ``mesh`` object if validation succeeds, or a flipped copy of
        it when its faces point inward. Use the returned mesh.

    Raises
    ------
    TypeError
        If ``mesh`` is not a ``trimesh.Trimesh``.
    ValueError
        If the mesh fails the selected preconditions.
    """
    if not isinstance(mesh, tm.Trimesh):
        raise TypeError(f"expected trimesh.Trimesh, got {type(mesh)!r}")

    if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
        raise ValueError("mesh faces must be triangles with shape (m, 3)")
    if mesh.vertices.ndim != 2 or mesh.vertices.shape[1] != 3:
        raise ValueError("mesh vertices must have shape (n, 3)")
    if mesh.faces.shape[0] == 0 or mesh.vertices.shape[0] == 0:
        raise ValueError("mesh is empty")

    if require_watertight and not bool(mesh.is_watertight):
        raise ValueError(_not_watertight_message(mesh))

    # Boundary edges: edges with multiplicity 1
    if require_watertight:
        edges = np.sort(np.asarray(mesh.faces[:, [0, 1, 1, 2, 2, 0]]).reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        n_boundary = int(np.sum(counts == 1))
        if n_boundary > 0:
            raise ValueError(
                f"mesh has {n_boundary} boundary edges; "
                "MCFS requires a closed surface without boundary"
            )

    try:
        comps = mesh.split(only_watertight=False)
        n_comp = len(comps)
    except Exception:
        n_comp = 1
    if n_comp != 1:
        raise ValueError(
            f"mesh must have exactly one connected component (found {n_comp})"
        )

    check_mcfs_sampling(mesh, warn=True)
    if require_watertight:
        mesh = _face_outward(mesh)
    return mesh


def _face_outward(mesh: tm.Trimesh) -> tm.Trimesh:
    """Return ``mesh``, or a flipped copy (with a warning) if its faces point inward.

    A closed surface whose triangles all face inward has negative volume. MCFS
    looks for medial targets on the side the faces point to, so on such a mesh
    every target lands outside and the skeleton collapses to a dot.
    """
    try:
        volume = float(mesh.volume)
    except Exception:
        return mesh
    if not (volume < 0.0):
        return mesh
    flipped = mesh.copy()
    flipped.invert()
    warnings.warn(
        "mesh faces point inward (its volume is negative), a common export "
        "mistake; pymcfs flipped the triangles of a copy so they point outward. "
        "Your mesh object is unchanged; fix the source file to silence this warning.",
        UserWarning,
        stacklevel=3,
    )
    return flipped


_REPAIR_HINT = (
    "Repair it first (e.g. load_and_repair / MeshManager.repair_mesh, or "
    "`pymcfs skeletonize --repair`) or fix the source mesh."
)


def _not_watertight_message(mesh: tm.Trimesh) -> str:
    """Say concretely why ``mesh`` is not watertight."""
    F = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    n_open = int(np.sum(counts == 1))
    n_crowded = int(np.sum(counts > 2))
    if n_open:
        return (
            f"mesh is not closed: it has {n_open} open edges (edges with a "
            "triangle on one side only), so it has holes or gaps. " + _REPAIR_HINT
        )
    if n_crowded:
        return (
            f"mesh is not watertight: {n_crowded} edges are shared by more than "
            "two triangles (parts glued along an edge, or duplicate faces). "
            + _REPAIR_HINT
        )
    return (
        "mesh is not watertight: its triangles are not consistently oriented. "
        + _REPAIR_HINT
    )


#: Longest edge, as a fraction of the bounding-box diagonal, above which a mesh
#: is reported as too coarse. Real scan/segmentation meshes sit well below 0.25.
COARSE_EDGE_FRACTION = 0.5


def check_mcfs_sampling(mesh: tm.Trimesh, *, warn: bool = False) -> bool:
    """Return True if ``mesh`` is sampled finely enough for MCFS.

    MCFS pulls each vertex toward a medial point found from the vertices
    themselves, so long stretches of surface with no vertices (for example a
    cylinder whose only vertices are on its two end rings) give a wrong
    skeleton. This flags meshes whose longest edge exceeds
    :data:`COARSE_EDGE_FRACTION` of the bounding-box diagonal.

    Parameters
    ----------
    mesh :
        Input ``trimesh.Trimesh``.
    warn :
        If True, emit a ``UserWarning`` for a coarse mesh.

    Returns
    -------
    bool
        False if the mesh is too coarse.
    """
    V = np.asarray(mesh.vertices, dtype=float)
    E = np.asarray(mesh.edges_unique, dtype=int)
    if V.shape[0] < 2 or E.shape[0] == 0:
        return True
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    if diag <= 0:
        return True
    longest = float(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).max())
    ok = longest <= COARSE_EDGE_FRACTION * diag
    if not ok and warn:
        warnings.warn(
            f"mesh is very coarsely sampled: its longest edge is "
            f"{longest / diag:.0%} of the bounding-box diagonal. MCFS needs "
            "vertices spread along the whole surface and may return a wrong "
            "skeleton; remesh it so triangles are more even in size (for "
            "example with isotropic remeshing in MeshLab / pymeshlab).",
            UserWarning,
            stacklevel=3,
        )
    return ok


def load_and_repair(
    mesh: tm.Trimesh | str,
    *,
    repair_kwargs: dict[str, Any] | None = None,
    file_format: str | None = None,
) -> tm.Trimesh:
    """Load (if needed) and prepare an MCFS-ready mesh.

    Soft-validates without requiring watertightness. If the mesh already meets
    full MCFS preconditions, returns it unchanged. Otherwise attempts common
    repairs and re-validates.

    Parameters
    ----------
    mesh :
        A ``trimesh.Trimesh`` or a filesystem path to load.
    repair_kwargs :
        Forwarded to :meth:`pymcfs.mesh.MeshManager.repair_mesh` when repair
        runs.
    file_format :
        Optional format hint when ``mesh`` is a path.

    Returns
    -------
    trimesh.Trimesh
        Mesh that passes :func:`validate_mcfs_mesh`.

    Raises
    ------
    TypeError
        If ``mesh`` is neither a path nor a ``trimesh.Trimesh``.
    ValueError
        If the mesh still fails MCFS validation after repair.
    """
    from .mesh import MeshManager

    if isinstance(mesh, str):
        mgr = MeshManager()
        logger.info("load_and_repair: loading %s", mesh)
        mgr.load_mesh(mesh, file_format=file_format, validate_mcfs=False)
        tri = mgr.mesh
    elif isinstance(mesh, tm.Trimesh):
        mgr = MeshManager(mesh)
        tri = mesh
    else:
        raise TypeError("mesh must be a trimesh.Trimesh or a filesystem path string")

    validate_mcfs_mesh(tri, require_watertight=False)
    try:
        tri = validate_mcfs_mesh(tri, require_watertight=True)
    except ValueError:
        kwargs = dict(repair_kwargs or {})
        kwargs.setdefault("verbose", False)
        logger.info(
            "load_and_repair: repairing mesh (n=%d f=%d)",
            len(tri.vertices),
            len(tri.faces),
        )
        tri = mgr.repair_mesh(**kwargs)
        tri = validate_mcfs_mesh(tri, require_watertight=True)
    else:
        logger.info(
            "load_and_repair: already MCFS-ready (n=%d f=%d); skipped repair",
            len(tri.vertices),
            len(tri.faces),
        )

    logger.info(
        "load_and_repair: ready (n=%d f=%d watertight=%s)",
        len(tri.vertices),
        len(tri.faces),
        tri.is_watertight,
    )
    return tri
