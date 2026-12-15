"""Skeleton resampling and polyline splitting must not change the graph's loops."""
import networkx as nx
import numpy as np
import pytest

from pymcfs.refine import resample_skeleton_graph
from pymcfs.skeleton import Skeleton


def _graph(edges, n_isolated=0):
    rng = np.random.default_rng(0)
    G = nx.Graph()
    for u, v in edges:
        for n in (u, v):
            if n not in G:
                G.add_node(n, pos=rng.random(3))
        G.add_edge(u, v)
    for k in range(n_isolated):
        G.add_node(1000 + k, pos=rng.random(3))
    return G


def _n_loops(G):
    return G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)


CASES = {
    # tail 0-1, loop 1-2-3-4-1 hanging off junction 1, tail 1-9
    "loop_on_junction": _graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 1), (1, 9)]),
    # junctions 1 and 4 joined by two separate paths
    "parallel_paths": _graph([(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 4), (4, 7)]),
    # junctions 1 and 3 joined by a direct edge and by a longer path
    "direct_plus_path": _graph([(0, 1), (1, 3), (1, 2), (2, 3), (3, 4)]),
    # a branch component next to a separate pure ring, plus an isolated node
    "ring_beside_branch": _graph(
        [(0, 1), (1, 2), (1, 3), (10, 11), (11, 12), (12, 13), (13, 10)], n_isolated=1
    ),
    "pure_ring": _graph([(0, 1), (1, 2), (2, 3), (3, 0)]),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("mode", ["compress", "uniform"])
def test_refine_preserves_loops_and_components(name, mode):
    G = CASES[name]
    # A large spacing forces "uniform" to use as few points per chain as it can.
    H = resample_skeleton_graph(G, mode=mode, spacing=100.0)
    assert _n_loops(H) == _n_loops(G)
    assert nx.number_connected_components(H) == nx.number_connected_components(G)
    assert not any(u == v for u, v in H.edges)


def test_compress_keeps_only_terminals_when_tree():
    G = _graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)])
    H = resample_skeleton_graph(G, mode="compress")
    assert set(H.nodes) == {0, 2, 4, 6}
    assert H.number_of_edges() == 3


@pytest.mark.parametrize("name", sorted(CASES))
def test_to_polylines_covers_every_edge_once(name):
    G = CASES[name]
    skel = Skeleton(nodes=np.zeros((0, 3)), edges=np.zeros((0, 2), dtype=int), graph=G)
    lines = skel.to_polylines()
    assert sum(len(pl) - 1 for pl in lines) == G.number_of_edges()
