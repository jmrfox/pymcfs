"""pymcfs: extract a 1D curve skeleton from a closed triangle mesh.

Mean-curvature flow contracts the surface toward the medial axis (Voronoi
poles), yielding a thin meso-skeleton surface that is then converted to a
curve graph and refined (prune / optional tip extension / resample).

User-facing paths::

    from pymcfs import skeletonize, contract_mesh, MeanCurvatureFlowSkeletonization

    skel = skeletonize(mesh)          # 1D curve skeleton
    V, F = contract_mesh(mesh)        # contracted meso-skeleton surface
    mcs = MeanCurvatureFlowSkeletonization(mesh)  # step-through driver

Also stable: ``validate_mcfs_mesh`` / ``load_and_repair``, the refine helpers
(``prune_*``, ``extend_tips``, ``resample_skeleton``), ``.cg`` I/O and the
optional ``MeshManager`` utilities.

Parameter proposals, parameter search, quality scoring and the settings
objects live in :mod:`pymcfs.experimental` and may change before 1.0.
"""

__version__ = "0.1.0"

from .mcfs import MeanCurvatureFlowSkeletonization
from .skeleton import (
    skeletonize,
    contract_mesh,
    curve_skeleton_from_mesh,
    Skeleton,
    resample_skeleton,
    prune_exterior_branches,
    prune_short_leaves,
    prune_thick_hubs,
    extend_tips,
)
from .mesh import MeshManager, example_mesh
from .validate import validate_mcfs_mesh, load_and_repair
from .cg_io import read_cg, write_cg

__all__ = [
    "skeletonize",
    "MeanCurvatureFlowSkeletonization",
    "Skeleton",
    "resample_skeleton",
    "prune_exterior_branches",
    "prune_short_leaves",
    "prune_thick_hubs",
    "extend_tips",
    "validate_mcfs_mesh",
    "load_and_repair",
    "contract_mesh",
    "curve_skeleton_from_mesh",
    "MeshManager",
    "example_mesh",
    "read_cg",
    "write_cg",
    "__version__",
]
