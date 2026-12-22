"""Tests for :mod:`medusa.graph`.

Expected values are textbook results on small binary graphs (complete, path,
star, two bridged triangles). Where a definition is shared, they were
cross-checked against networkx while writing these tests.
"""
import numpy as np
import pytest

import medusa.graph as graph
from medusa.graph import (
    assortativity,
    betweenness,
    clustering_coefficient,
    density,
    efficiency,
    eigen_centrality,
    modularity,
    participation_coefficient,
    path_length,
    transitivity,
)


# --------------------------------------------------------------------------- #
# Small reference graphs
# --------------------------------------------------------------------------- #
def complete(n: int) -> np.ndarray:
    return np.ones((n, n)) - np.eye(n)


def path(n: int) -> np.ndarray:
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    return W


def star(n: int) -> np.ndarray:
    """Node 0 is the hub."""
    W = np.zeros((n, n))
    W[0, 1:] = W[1:, 0] = 1.0
    return W


def bridged_triangles() -> np.ndarray:
    """Triangles {0, 1, 2} and {3, 4, 5}, joined by the edge 2-3."""
    W = np.zeros((6, 6))
    W[:3, :3] = W[3:, 3:] = 1.0
    np.fill_diagonal(W, 0.0)
    W[2, 3] = W[3, 2] = 1.0
    return W


@pytest.fixture
def weighted():
    rng = np.random.default_rng(0)
    W = rng.random((6, 6))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0.0)
    return W


# --------------------------------------------------------------------------- #
# Contract shared by every public metric
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", graph.__all__)
def test_metric_runs_and_leaves_its_input_unchanged(name, weighted):
    """Every metric runs on a weighted graph and never writes into ``W``."""
    original = weighted.copy()
    getattr(graph, name)(weighted)
    np.testing.assert_array_equal(weighted, original)


@pytest.mark.parametrize("name", graph.__all__)
def test_metric_rejects_a_non_square_matrix(name):
    with pytest.raises(ValueError, match="square"):
        getattr(graph, name)(np.ones((3, 4)))


# --------------------------------------------------------------------------- #
# Golden values
# --------------------------------------------------------------------------- #
def test_betweenness_of_path_and_star():
    np.testing.assert_allclose(betweenness(path(3)).ravel(), [0.0, 1.0, 0.0])
    np.testing.assert_allclose(betweenness(star(4)).ravel(), [1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(("direct", "expected_middle"), [(0.1, 1.0), (10.0, 0.0)])
def test_betweenness_treats_weights_as_strengths(direct, expected_middle):
    """A weak direct 0-2 link (long) routes through node 1; a strong one (short) does not."""
    W = np.array([[0.0, 1.0, direct],
                  [1.0, 0.0, 1.0],
                  [direct, 1.0, 0.0]])
    assert betweenness(W)[1, 0] == pytest.approx(expected_middle)


def test_assortativity_counts_only_connected_pairs():
    assert assortativity(star(5)) == pytest.approx(-1.0)      # hub-leaf only
    assert assortativity(path(4)) == pytest.approx(-0.5)


def test_clustering_and_transitivity():
    np.testing.assert_allclose(np.ravel(clustering_coefficient(complete(4))), 1.0)
    np.testing.assert_allclose(np.ravel(clustering_coefficient(star(4))), 0.0)
    assert transitivity(complete(4)) == pytest.approx(1.0)


def test_global_density():
    assert density(complete(4))[0] == pytest.approx(1.0)
    assert density(path(3))[0] == pytest.approx(2 / 3)          # 2 of 3 edges


def test_efficiency_of_a_complete_graph():
    global_eff, nodal_eff = efficiency(complete(4))
    assert global_eff == pytest.approx(1.0)
    np.testing.assert_allclose(nodal_eff, 1.0)


def test_efficiency_handles_leaf_and_isolated_nodes():
    """Regression: a node with a single neighbour used to raise IndexError."""
    W = np.zeros((5, 5))
    for i, j in [(0, 1), (1, 2), (0, 2), (2, 3)]:      # triangle + leaf 3, node 4 isolated
        W[i, j] = W[j, i] = 1.0
    global_eff, nodal_eff = efficiency(W)
    assert global_eff == pytest.approx(0.5)
    np.testing.assert_allclose(nodal_eff, [1.0, 1.0, 1 / 3, 0.0, 0.0])


def test_characteristic_path_length():
    assert path_length(complete(4))[0] == pytest.approx(1.0)
    assert path_length(path(4))[0] == pytest.approx(10 / 6)


def test_path_length_flags_are_applied():
    """Regression: both flags used to raise AttributeError and were never applied."""
    two_edges = np.zeros((4, 4))
    two_edges[0, 1] = two_edges[1, 0] = two_edges[2, 3] = two_edges[3, 2] = 1.0
    assert path_length(two_edges)[0] == np.inf                    # inf paths included
    assert path_length(two_edges, infinite_dist=False)[0] == pytest.approx(1.0)
    # The 3 zero self-distances join the 6 unit distances of K3
    assert path_length(complete(3), diagonal_dist=True)[0] == pytest.approx(6 / 9)


def test_eigen_centrality_is_uniform_on_a_complete_graph():
    centrality = np.ravel(eigen_centrality(complete(4)))
    np.testing.assert_allclose(centrality, centrality[0])


def test_modularity_finds_the_two_triangles():
    q, communities = modularity(bridged_triangles())
    assert q == pytest.approx(5 / 14)        # 2 * (3/7 - (7/14) ** 2)
    communities = communities.ravel()
    assert len(set(communities[:3])) == 1 and len(set(communities[3:])) == 1
    assert communities[0] != communities[3]


@pytest.mark.xfail(strict=True, reason=(
    "degree() returns half the textbook strength on symmetric matrices, so "
    "participation_coefficient falls outside [0, 1]. See TODO.md K13."))
def test_participation_coefficient_of_bridged_triangles():
    """Inner nodes keep all links in-module (0); bridge nodes get 1 - (2^2 + 1^2) / 3^2."""
    np.testing.assert_allclose(participation_coefficient(bridged_triangles()).ravel(),
                               [0.0, 0.0, 4 / 9, 4 / 9, 0.0, 0.0])
