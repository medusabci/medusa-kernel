import numpy as np
from numpy.typing import NDArray

from medusa.graph.degree import (
    degree,
    _is_symmetric,
    _is_triangular,
    _without_self_loops,
)

__all__ = ["density"]


def density(W: NDArray) -> tuple[float, NDArray]:
    """Computes global and nodal weighted density."""

    deg = degree(W)
    W = _without_self_loops(np.asarray(W))
    n = W.shape[0]

    if n < 2:
        return float("nan"), np.full(n, np.nan)

    if _is_symmetric(W) or _is_triangular(W):
        max_degree = n - 1
    else:
        max_degree = 2 * (n - 1)

    nodal_den = deg / max_degree
    global_den = float(np.mean(nodal_den))

    return global_den, nodal_den