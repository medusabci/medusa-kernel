import numpy as np
from numpy.typing import NDArray

from medusa.graph.clustering_coefficient import clustering_coefficient
from medusa.graph.degree import (
    _is_symmetric,
    _is_triangular,
    _without_self_loops,
)

__all__ = ["transitivity"]


def transitivity(W: NDArray) -> float:
    """Computes weighted graph transitivity."""

    W = np.asarray(W)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W matrix must be square")

    if not np.issubdtype(W.dtype, np.number) or np.iscomplexobj(W):
        raise ValueError("W must contain real numeric values")

    W = _without_self_loops(W)

    if not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("W must contain finite, non-negative weights")

    # Support undirected graphs stored as triangular matrices
    if not _is_symmetric(W) and _is_triangular(W):
        W = W + W.T

    # Binary nodal degree and number of triples
    k = np.count_nonzero(W, axis=1)
    triples = k * (k - 1)

    if triples.sum() == 0:
        return float("nan")

    # Preserve the original definition for directed graphs
    if not _is_symmetric(W):
        triangles = np.diag(
            np.linalg.matrix_power(np.cbrt(W), 3)
        )
        return float(triangles.sum() / triples.sum())

    # Undirected graph: weighted mean of nodal clustering
    clc = clustering_coefficient(W)

    return float(np.average(clc, weights=triples))