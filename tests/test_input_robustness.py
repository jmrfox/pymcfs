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
    skel = _skeletonize_quietly(_jittered_cylinder())
    assert skel.notes == []
    assert skel.stop_reason == "converged"


def _load(path):
    from pymcfs.mesh import MeshManager

    return MeshManager().load_mesh(str(path), validate_mcfs=False)


def test_stl_and_obj_of_the_same_shape_load_and_skeletonize_alike(tmp_path):
    # STL keeps 32-bit coordinates and numbers corners in the order triangles
    # use them; MCFS output depends slightly on vertex order. Give the OBJ the
    # same precision and order so any difference comes from loading alone.
    base = _jittered_cylinder()
    order = list(dict.fromkeys(base.faces.ravel().tolist()))
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    V32 = base.vertices[order].astype(np.float32).astype(float)
    shape = tm.Trimesh(V32, rank[base.faces], process=False)
    shape.export(tmp_path / "cyl.obj", digits=17)  # exact round trip
    shape.export(tmp_path / "cyl.stl")

    from_obj = _load(tmp_path / "cyl.obj")
    from_stl = _load(tmp_path / "cyl.stl")

    assert from_stl.is_watertight
    assert np.array_equal(from_stl.faces, from_obj.faces)
    assert np.allclose(from_stl.vertices, from_obj.vertices, rtol=0, atol=1e-15)
    a = _skeletonize_quietly(from_obj)
    b = _skeletonize_quietly(from_stl)
    assert b.stop_reason == "converged"
    assert b.nodes.shape == a.nodes.shape
    assert _max_gap(a.nodes, b.nodes) < 1e-4


def test_parts_that_only_touch_are_not_glued_together(tmp_path):
    from pymcfs import validate_mcfs_mesh

    left = tm.creation.box()
    right = tm.creation.box()
    right.apply_translation([1.0, 0.0, 0.0])  # shares a whole face with ``left``
    tm.util.concatenate([left, right]).export(tmp_path / "touching.stl")

    mesh = _load(tmp_path / "touching.stl")
    with pytest.raises(ValueError):
        validate_mcfs_mesh(mesh)
    assert len(mesh.split(only_watertight=False)) >= 2


def test_stl_with_a_hole_says_it_is_not_closed(tmp_path):
    from pymcfs import validate_mcfs_mesh

    base = _jittered_cylinder()
    holed = tm.Trimesh(base.vertices, base.faces[1:], process=False)
    holed.export(tmp_path / "holed.stl")
    mesh = _load(tmp_path / "holed.stl")
    # Corners are joined, so the mesh is one piece with one small hole, which
    # the message names instead of a confusing piece count.
    with pytest.raises(ValueError, match="3 open edges"):
        validate_mcfs_mesh(mesh)


def _boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_failed_medial_targets_warn_and_are_noted_without_changing_settings(monkeypatch):
    import pymcfs.mcfs as mcfs

    monkeypatch.setattr(mcfs, "compute_voronoi_poles", _boom)
    with pytest.warns(RuntimeWarning, match="medial targets could not be computed"):
        driver = mcfs.MeanCurvatureFlowSkeletonization(_jittered_cylinder(), medial_weight=5.0)
    assert driver.medial_weight == 5.0  # the caller's setting is left alone
    driver.contract_until_convergence()
    skel = driver.convert_to_skeleton()
    assert any("medial targets could not be computed" in n for n in skel.notes)
    assert skel.stop_reason == "converged_with_fallback"
    assert skel.converged is True


def test_failed_inside_test_warns_and_drops_the_pull(monkeypatch):
    import pymcfs.mcfs as mcfs

    monkeypatch.setattr(mcfs, "points_inside_mesh", _boom)
    with pytest.warns(RuntimeWarning, match="inside test failed"):
        driver = mcfs.MeanCurvatureFlowSkeletonization(_jittered_cylinder())
    # Targets of unknown position must not pull the surface (they may be outside).
    assert not driver.pole_valid.any()
    driver.contract_until_convergence()
    skel = driver.convert_to_skeleton(prune_exterior=False, extend_tips=False)
    notes = [n for n in skel.notes if "inside test failed" in n]
    assert len(notes) == 1  # recorded once, however often it failed
    assert skel.stop_reason == "converged_with_fallback"
    assert skel.converged is True
