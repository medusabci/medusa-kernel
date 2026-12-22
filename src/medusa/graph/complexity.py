import numpy as np
from numpy.typing import NDArray

from medusa.graph.degree import (
    _is_symmetric,
    _is_triangular,
)

__all__ = ["complexity"]


def complexity(W: NDArray) -> float:
    """
    Computes the Shannon graph complexity of a weighted undirected graph
    as the product of normalized Shannon entropy and divergence from
    a uniform weight distribution.

    Parameters
    ----------
    W : NDArray
        Weighted adjacency matrix with non-negative weights.

    Returns
    -------
    float
        Global graph complexity in the range [0, 1].
        NaN if complexity is undefined.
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

    # Support triangular adjacency matrices
    if not _is_symmetric(W) and _is_triangular(W):
        W = W + W.T

    if not _is_symmetric(W):
        raise ValueError("W must represent an undirected graph")

    # Extract edge weights without duplicates
    weights = W[np.triu_indices(W.shape[0], k=1)]
    m = weights.size

    # Complexity is undefined for fewer than two possible edges
    if m < 2:
        return float("nan")

    # Empty graph
    scale = weights.max()

    if scale == 0:
        return 0.0

    # Normalized weight distribution
    p = weights / scale
    p /= p.sum()

    # Normalized Shannon entropy
    positive = p[p > 0]
    H = -np.sum(positive * np.log2(positive)) / np.log2(m)

    # Normalized divergence from the uniform distribution
    D = np.sqrt(m / (m - 1)) * np.linalg.norm(p - 1 / m)

    # Shannon graph complexity
    return float(H * D)