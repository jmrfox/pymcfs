"""Experimental parts of pymcfs: they may change in any release before 1.0.

Everything here works and is tested, but names, parameters, defaults and
scores may still change as the methods are refined:

- **Parameter proposals**: :func:`propose_mcfs_params` and
  :func:`mesh_mcfs_features` suggest contraction weights from mesh shape (also
  used by ``skeletonize(..., profile="auto")``).
- **Parameter search**: :func:`search_mcfs_params` tries several weight
  settings and keeps the best-scoring skeleton (also
  ``skeletonize(..., parameter_search=True)``).
- **Quality scoring**: :func:`analyze_skeleton` / :func:`score_skeleton`
  measure how well a skeleton fits its mesh.
- **Settings objects**: :class:`SkeletonizeSettings`,
  :class:`ContractionSettings`, :class:`RefineSettings` and
  :class:`McfsParams` (accepted by ``skeletonize(settings=..., params=...)``).
  The keyword arguments of :func:`pymcfs.skeletonize` are the stable way to
  set options.

Import from here::

    from pymcfs.experimental import propose_mcfs_params, search_mcfs_params
"""

from .config import ContractionSettings, RefineSettings, SkeletonizeSettings
from .params import (
    BranchingPreference,
    McfsParams,
    MeshMcfsFeatures,
    mesh_mcfs_features,
    propose_mcfs_params,
)
from .quality import (
    SkeletonQualityReport,
    SkeletonScore,
    analyze_skeleton,
    score_skeleton,
)
from .search import McfsSearchResult, score_skeleton_candidate, search_mcfs_params

__all__ = [
    "propose_mcfs_params",
    "mesh_mcfs_features",
    "McfsParams",
    "MeshMcfsFeatures",
    "BranchingPreference",
    "search_mcfs_params",
    "McfsSearchResult",
    "score_skeleton_candidate",
    "analyze_skeleton",
    "score_skeleton",
    "SkeletonQualityReport",
    "SkeletonScore",
    "SkeletonizeSettings",
    "ContractionSettings",
    "RefineSettings",
]
