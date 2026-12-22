import numpy as np
from numpy.typing import NDArray

from medusa.graph.degree import (
    _is_symmetric,
    _is_triangular,
)

__all__ = ["clustering_coefficient"]


def clustering_coefficient(W: NDArray) -> NDArray:
    """
    Computes the weighted clustering coefficient of each node.

    Supports undirected, directed and triangular adjacency matrices.
    Self-connections are ignored.

    Parameters
    ----------
    W : NDArray
        Weighted adjacency matrix with non-negative weights.

    Returns
    -------
    NDArray
        Nodal clustering coefficient, shape (n_nodes,).
        Nodes without possible triangles receive a value of zero.
    """

    W = np.asarray(W)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W matrix must be square")

    if not np.issubdtype(W.dtype, np.number) or np.iscomplexobj(W):
        raise ValueError("W must contain real numeric values")

    W = W.astype(float, copy=True)

    # Remove self-connections
    np.fill_diagonal(W, 0.0)

    if not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("W must contain finite, non-negative weights")

    # Support undirected graphs stored as triangular matrices
    if not _is_symmetric(W) and _is_triangular(W):
        W = W + W.T

    # Binary adjacency matrix
    A = (W > 0).astype(float)

    # Symmetrized cube-root weighted adjacency matrix
    S = np.cbrt(W) + np.cbrt(W.T)

    # Total binary degree
    K = np.sum(A + A.T, axis=1)

    # Weighted triangles
    triangles = np.diag(S @ S @ S) / 2.0

    # Number of possible triangles
    denominator = K * (K - 1) - 2 * np.diag(A @ A)

    # Nodal clustering coefficient
    nodal_clc = np.divide(
        triangles,
        denominator,
        out=np.zeros(W.shape[0]),
        where=denominator > 0,
    )

    return nodal_clc