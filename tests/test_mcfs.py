"""Tests for MCFS driver and remeshing."""
import time
import numpy as np
import networkx as nx
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh as tm
import pytest

from pymcfs.laplacian import mcfs_cotangent_laplacian
from pymcfs.mcfs import MeanCurvatureFlowSkeletonization
from pymcfs.mesh import example_mesh
from pymcfs.remesh import collapse_short_edges, split_obtuse_faces
from pymcfs.skeleton import skeletonize, contract_mesh
from pymcfs.validate import validate_mcfs_mesh


def test_collapse_short_edges_reduces_vertices():
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    n0 = V.shape[0]
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    V2, F2, ncoll, *_ = collapse_short_edges(V, F, min_edge_length=0.15 * diag)
    assert ncoll > 0
    assert V2.shape[0] < n0
    assert F2.ndim == 2 and F2.shape[1] == 3
    assert np.all((F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0]))


def test_collapse_short_edges_golden_icosphere():
    """Bit-stable collapse vs pre-Numba golden on a fixed icosphere."""
    import hashlib

    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    V2, F2, ncoll, *_ = collapse_short_edges(V, F, min_edge_length=0.15 * diag)
    assert ncoll == 142
    assert V2.shape == (20, 3)
    assert F2.shape == (36, 3)
    # Exact vertices and exact triangles (corners and winding), but independent
    # of the order triangles are listed in: trimesh versions list the input
    # icosphere's faces in different orders, which reorders F2 only.
    F2 = np.asarray(F2)
    starts = np.argmin(F2, axis=1)
    F_canon = np.stack([np.roll(f, -k) for f, k in zip(F2, starts)])
    F_canon = F_canon[np.lexsort(F_canon.T[::-1])].astype(np.int64)
    digest = hashlib.sha256(
        np.ascontiguousarray(V2).tobytes() + np.ascontiguousarray(F_canon).tobytes()
    ).hexdigest()
    assert digest == "fce1a1eaafa752a146596e5aa5333aa554a9015893bd799197645e76081b8578"


def test_collapse_short_edges_carries_pole_valid_by_index():
    """A collapsed vertex inherits the validity of whichever pole it kept."""
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    poles = V * 0.5
    valid = np.zeros(V.shape[0], dtype=bool)
    valid[::2] = True

    V2, F2, ncoll, _, poles2, valid2 = collapse_short_edges(
        V, F, min_edge_length=0.15 * diag, poles=poles, pole_valid=valid
    )
    assert ncoll > 0
    assert valid2.shape[0] == V2.shape[0] == poles2.shape[0]

    validity_of_pole = {
        tuple(p): bool(v) for p, v in zip(poles.tolist(), valid.tolist())
    }
    for p, v in zip(poles2.tolist(), valid2.tolist()):
        assert validity_of_pole[tuple(p)] == v


def test_split_obtuse_faces_grows_pole_valid_with_new_vertices():
    V = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.01, 0.0],
            [0.5, -0.01, 0.0],
        ],
        dtype=float,
    )
    F = np.array([[0, 1, 2], [1, 0, 3]], dtype=int)
    valid = np.ones(V.shape[0], dtype=bool)
    V2, _F2, n, _fixed, _poles, valid2, _split = split_obtuse_faces(
        V, F, max_angle_deg=90.0, poles=V.copy(), pole_valid=valid
    )
    assert n >= 1
    assert valid2.shape[0] == V2.shape[0]
    # Pre-existing validity is preserved; new vertices are placeholders for the
    # caller's batched containment test.
    assert bool(valid2[: V.shape[0]].all())
    assert not bool(valid2[V.shape[0] :].any())


def test_split_obtuse_faces_runs():
    # Starlab splits an interior edge only when both incident triangles have
    # large opposite angles.
    V = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.01, 0.0],
            [0.5, -0.01, 0.0],
        ],
        dtype=float,
    )
    F = np.array([[0, 1, 2], [1, 0, 3]], dtype=int)
    V2, F2, n, *_ = split_obtuse_faces(V, F, max_angle_deg=90.0)
    assert n >= 1
    assert V2.shape[0] > V.shape[0]
    assert F2.shape[0] >= 4


def test_mcfs_contract_reduces_area_and_vertices():
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    n0, a0 = len(mesh.vertices), float(mesh.area)
    mcs = MeanCurvatureFlowSkeletonization(
        mesh,
        attraction_weight=0.1,
        medial_weight=0.0,
        max_iterations=25,
        area_variation_factor=1e-5,
        verbose=False,
    )
    mcs.contract_until_convergence()
    assert mcs._surface_area() < a0
    assert mcs.V.shape[0] <= n0
    assert mcs.V.shape[0] < n0 or mcs.fixed.any()


def test_contract_geometry_uses_starlab_stacked_least_squares():
    """Guard against regressing to the amalgamated n×n system.

    Starlab / CGAL / the paper solve the stacked overdetermined system

        [W_L L; W_H; W_P] X ≈ [0; W_H V; W_P P]

    via normal equations. The older square amalgam

        (W_L L + W_H + W_P) X = W_H V + W_P P

    is a different operator and must stay rejected.
    """
    mesh = tm.creation.icosphere(subdivisions=1, radius=1.0)
    mcs = MeanCurvatureFlowSkeletonization(
        mesh,
        attraction_weight=0.1,
        medial_weight=0.2,
        gate_exterior_poles=False,
        verbose=False,
    )
    V0 = mcs.V.copy()
    wL, wH, wM = mcs._update_constraint_weights()
    L = mcfs_cotangent_laplacian(mcs.V, mcs.F).tocsr()
    diag = np.asarray(L.diagonal()).ravel()
    L_off = L - sp.diags(diag, format="csr", shape=L.shape)
    L_weighted = (sp.diags(wL) @ L_off) + sp.diags(diag, format="csr")
    A = sp.vstack([L_weighted, sp.diags(wH), sp.diags(wM)], format="csc")
    B = np.vstack([np.zeros_like(V0), wH[:, None] * V0, wM[:, None] * mcs.poles])
    assert A.shape == (3 * V0.shape[0], V0.shape[0])

    AtA = (A.T @ A).tocsc()
    AtB = A.T @ B
    amalgam = (sp.diags(wL) @ L + sp.diags(wH) + sp.diags(wM)).tocsc()
    # The two operators are not the same matrix.
    assert (AtA - amalgam).nnz > 0

    expected = np.column_stack([spla.spsolve(AtA, AtB[:, c]) for c in range(3)])
    mcs.contract_geometry()
    assert np.allclose(mcs.V, expected, atol=1e-9)
    assert float(mcs._surface_area()) < float(mesh.area)


def test_skeletonize_sphere_is_sparse():
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    n0 = len(mesh.vertices)
    skel = skeletonize(
        mesh,
        max_iterations=30,
        attraction_weight=0.1,
        medial_weight=0.0,
        resample="compress",
    )
    assert skel.nodes.shape[0] > 0
    assert skel.edges.shape[0] > 0
    assert skel.nodes.shape[0] < n0
    G = skel.graph
    cycles = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
    assert cycles <= 5


def test_contract_mesh_reduces_complexity():
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    Vt, Ft = contract_mesh(mesh, max_iterations=20, medial_weight=0.0)
    assert Vt.shape[0] <= mesh.vertices.shape[0]
    assert Ft.shape[0] <= mesh.faces.shape[0]
    assert Vt.shape[0] < mesh.vertices.shape[0] or Ft.shape[0] < mesh.faces.shape[0]


def test_mcfs_timeout_stops(monkeypatch):
    import pymcfs.mcfs as mcfs_mod

    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    mcs = MeanCurvatureFlowSkeletonization(
        mesh,
        attraction_weight=0.1,
        medial_weight=0.0,
        max_iterations=500,
        timeout_seconds=1.0,
        verbose=False,
    )
    # Make the limit expire right after it is set, without racing the real
    # clock (Windows' clock ticks only every ~15 ms, so a tiny real limit can
    # still let a fast run converge first).
    real_monotonic = time.monotonic
    calls = {"n": 0}

    def fake_monotonic():
        calls["n"] += 1
        return real_monotonic() + (0.0 if calls["n"] == 1 else 3600.0)

    monkeypatch.setattr(mcfs_mod.time, "monotonic", fake_monotonic)
    t0 = real_monotonic()
    with pytest.warns(RuntimeWarning, match="timeout_seconds"):
        mcs.contract_until_convergence()
    assert real_monotonic() - t0 < 5.0
    assert mcs.stop_reason == "timeout"
    assert not mcs.converged


def test_no_time_limit_by_default():
    from pymcfs.config import ContractionSettings

    assert ContractionSettings().timeout_seconds is None
    mesh = tm.creation.icosphere(subdivisions=1, radius=1.0)
    assert MeanCurvatureFlowSkeletonization(mesh).timeout_seconds is None


def test_skeleton_reports_iteration_limit():
    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    with pytest.warns(RuntimeWarning, match="max_iterations=2"):
        skel = skeletonize(mesh, max_iterations=2, medial_weight=0.0)
    assert skel.converged is False
    assert skel.stop_reason == "max_iterations"


def test_converged_run_does_not_warn(cylinder_mesh):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        skel = skeletonize(cylinder_mesh)
    assert skel.converged is True
    assert skel.stop_reason == "converged"


def test_search_candidates_do_not_warn(monkeypatch):
    """warn=False silences the per-run warning but still records why it stopped."""
    import warnings

    mesh = tm.creation.icosphere(subdivisions=2, radius=1.0)
    mcs = MeanCurvatureFlowSkeletonization(mesh, medial_weight=0.0, max_iterations=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mcs.contract_until_convergence(warn=False)
    assert mcs.stop_reason == "max_iterations"


def test_collapse_does_not_raise_nameerror():
    mesh = tm.creation.icosphere(subdivisions=1, radius=1.0)
    diag = float(np.linalg.norm(mesh.vertices.max(0) - mesh.vertices.min(0)))
    V2, F2, n, *_ = collapse_short_edges(
        np.asarray(mesh.vertices, float),
        np.asarray(mesh.faces, int),
        min_edge_length=0.2 * diag,
    )
    assert isinstance(n, int)
    assert V2.ndim == 2


def test_validate_rejects_open_mesh():
    # Single triangle is not watertight
    mesh = tm.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    with pytest.raises(ValueError):
        validate_mcfs_mesh(mesh)


def test_cylinder_skeleton_is_long_and_centered():
    mesh = example_mesh("cylinder", radius=0.5, height=2.0, sections=24, height_sections=12)
    assert mesh.is_watertight
    skel = skeletonize(
        mesh,
        max_iterations=80,
        profile="starlab",
        timeout_seconds=60,
    )
    assert skel.nodes.shape[0] >= 2
    assert skel.edges.shape[0] >= 1
    total_len = float(
        sum(np.linalg.norm(skel.nodes[u] - skel.nodes[v]) for u, v in skel.edges)
    )
    # Expect a substantial fraction of the cylinder height (2.0)
    assert total_len > 0.8
    # Nodes should lie near the axis
    rad = np.linalg.norm(skel.nodes[:, :2], axis=1)
    assert float(rad.mean()) < 0.15
    G = skel.graph
    assert nx.number_connected_components(G) == 1
    assert G.number_of_edges() - G.number_of_nodes() + 1 == 0
    degrees = list(dict(G.degree()).values())
    assert degrees.count(1) == 2
    assert all(degree in (1, 2) for degree in degrees)


def test_validate_warns_on_coarse_mesh(unit_sphere):
    import warnings

    from pymcfs.validate import check_mcfs_sampling

    end_rings_only = tm.creation.cylinder(radius=0.5, height=2.0, sections=32)
    with pytest.warns(UserWarning, match="coarsely sampled"):
        validate_mcfs_mesh(end_rings_only)
    assert not check_mcfs_sampling(end_rings_only)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        validate_mcfs_mesh(unit_sphere)
