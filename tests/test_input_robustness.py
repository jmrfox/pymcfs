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


def _inside_out(mesh: tm.Trimesh) -> tm.Trimesh:
    """The same surface with every triangle's corner order reversed (faces point inward)."""
    return tm.Trimesh(mesh.vertices.copy(), mesh.faces[:, ::-1].copy(), process=False)


def test_validation_flips_an_inside_out_mesh_on_a_copy():
    from pymcfs import validate_mcfs_mesh

    flipped = _inside_out(_jittered_cylinder())
    faces_before = flipped.faces.copy()
    with pytest.warns(UserWarning, match="inward"):
        checked = validate_mcfs_mesh(flipped)
    assert checked is not flipped
    assert checked.volume > 0
    assert np.array_equal(flipped.faces, faces_before)  # the caller's mesh is untouched


def test_inside_out_mesh_gives_the_same_skeleton():
    base = _jittered_cylinder()
    ref = _skeletonize_quietly(base)
    with pytest.warns(UserWarning, match="inward"):
        got = skeletonize(_inside_out(base))
    assert got.stop_reason == "converged"
    assert got.nodes.shape == ref.nodes.shape
    assert _max_gap(got.nodes, ref.nodes) < 1e-6
    assert any("inward" in note for note in got.notes)


def test_warns_when_almost_all_medial_targets_are_outside(monkeypatch):
    # Stand in for a mesh where the inside test rejects every medial target
    # (for example one that is not really closed): the run must say so.
    import pymcfs.mcfs as mcfs

    monkeypatch.setattr(
        mcfs, "points_inside_mesh", lambda mesh, pts, fast=False: np.zeros(len(pts), bool)
    )
    with pytest.warns(RuntimeWarning, match="medial targets"):
        skel = skeletonize(_jittered_cylinder())
    assert any("medial targets" in note for note in skel.notes)


def test_a_normal_run_has_no_notes():
    assert _skeletonize_quietly(_jittered_cylinder()).notes == []
