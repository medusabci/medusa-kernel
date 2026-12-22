import numpy as np
from numpy.typing import NDArray

# Medusa imports
from medusa.graph.degree import (
    _is_symmetric,
    _is_triangular,
    _without_self_loops,
    degree,
)

__all__ = ["density"]


def density(W: NDArray) -> tuple[float, NDArray]:
    """
    Weighted density: how much of the possible connection weight is present.

    Global density is the total connection weight divided by the number of
    possible connections. Nodal density is each node's degree divided by its
    largest possible degree. With binary weights these are the fraction of
    possible edges (as in the Brain Connectivity Toolbox) and the fraction of
    possible neighbours. Self-loops are ignored. A symmetric or triangular
    ``W`` is read as an undirected graph, anything else as directed (see
    :func:`~medusa.graph.degree.degree`).

    Parameters
    ----------
    W :
        Weighted adjacency matrix, shape ``(n_nodes, n_nodes)``, with
        non-negative weights.

    Returns
    -------
    global_den :
        Global density.
    nodal_den :
        Nodal density, shape ``(n_nodes,)``.

    Raises
    ------
    ValueError
        If ``W`` is not square or not numeric.

    Examples
    --------
    >>> import numpy as np
    >>> from medusa.graph.density import density
    >>> W = np.array([[0., 1., 0.],
    ...               [1., 0., 1.],
    ...               [0., 1., 0.]])
    >>> global_den, nodal_den = density(W)   # 2 of the 3 possible edges
    >>> round(float(global_den), 3)
    0.667
    >>> nodal_den
    array([0.5, 1. , 0.5])

    """
    deg = degree(W)                      # validates W
    W = _without_self_loops(np.asarray(W))
    n = W.shape[0]

    total_weight = np.sum(deg) / 2       # every connection is counted at both ends
    if _is_symmetric(W) or _is_triangular(W):       # undirected
        n_possible = n * (n - 1) / 2
        max_degree = n - 1
    else:                                           # directed: in + out
        n_possible = n * (n - 1)
        max_degree = 2 * (n - 1)

    global_den = float(total_weight / n_possible)
    nodal_den = deg / max_degree
    return global_den, nodal_den
