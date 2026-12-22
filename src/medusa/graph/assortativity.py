import numpy as np
from numpy.typing import NDArray

__all__ = ["assortativity"]


def assortativity(W: NDArray) -> float:
    """
    Computes the weighted strength assortativity of an undirected graph.

    Parameters
    ----------
    W : NDArray
        Weighted adjacency matrix with non-negative weights.

    Returns
    -------
    float
        Weighted assortativity coefficient in the range [-1, 1].
        NaN if assortativity is undefined.
    """
    W = np.array(W, dtype=float, copy=True)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")

    # Remove self-connections
    np.fill_diagonal(W, 0.0)

    if not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("W must contain finite, non-negative weights")

    # Support symmetric and triangular matrices
    if not np.allclose(W, W.T, rtol=1e-10, atol=1e-12):
        if np.all(W == np.triu(W)) or np.all(W == np.tril(W)):
            W = W + W.T
        else:
            raise ValueError("W must represent an undirected graph")
    else:
        W = (W + W.T) / 2

    if not W.size or W.max() == 0:
        return float("nan")

    # Normalize weights for numerical stability
    W /= W.max()

    # Nodal strength
    s = W.sum(axis=1)

    # Check for constant strength
    if np.ptp(s) <= 1e-12 * s.max():
        return float("nan")

    # Weighted mean and centered strengths
    mu = np.dot(s, s) / s.sum()
    d = s - mu

    # Weighted Pearson correlation
    numerator = d @ W @ d
    denominator = np.dot(s, d**2)

    if denominator <= 0:
        return float("nan")

    return float(np.clip(numerator / denominator, -1.0, 1.0))