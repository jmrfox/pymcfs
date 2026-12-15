"""Same shape, different input: moved, inside-out and STL meshes skeletonize alike."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import trimesh as tm
from scipy.spatial import cKDTree

from pymcfs import skeletonize
from pymcfs.mesh import example_mesh


def _jittered_cylinder() -> tm.Trimesh:
    """A cylinder whose vertices are nudged slightly, as in a real scan."""
    cyl = example_mesh("cylinder", sections=16)
    rng = np.random.default_rng(0)
    V = cyl.vertices + rng.normal(scale=0.003, size=cyl.vertices.shape)
    return tm.Trimesh(V, cyl.faces, process=False)


def _max_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance from any point of one set to the nearest point of the other."""
    return max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max())


def _skeletonize_quietly(mesh: tm.Trimesh, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return skeletonize(mesh, **kw)


@pytest.mark.parametrize("offset", [1e3, 1e5])
def test_moved_mesh_gives_the_same_skeleton_moved(offset):
    base = _jittered_cylinder()
    shift = np.array([offset, -0.5 * offset, 0.25 * offset])
    moved = tm.Trimesh(base.vertices + shift, base.faces, process=False)

    ref = _skeletonize_quietly(base)
    got = _skeletonize_quietly(moved)

    assert ref.stop_reason == "converged"
    assert got.stop_reason == "converged"
    assert got.nodes.shape == ref.nodes.shape
    # The cylinder is 2 units tall; 1e-4 is far below any visible difference.
    assert _max_gap(got.nodes - shift, ref.nodes) < 1e-4
