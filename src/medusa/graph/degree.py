import numpy as np
from numpy.typing import NDArray

__all__ = ["degree"]


def _without_self_loops(W: NDArray) -> NDArray:
    """Copy of ``W`` with the main diagonal set to zero."""
    return W - np.diag(np.diag(W))


def _is_symmetric(W: NDArray) -> bool:
    """True when ``W`` equals its transpose, up to floating-point noise."""
    return bool(np.allclose(W, W.T, rtol=1e-10, atol=1e-12))


def _is_triangular(W: NDArray) -> bool:
    """True when ``W`` has entries on one side of the diagonal only."""
    return bool(np.allclose(W, np.triu(W), rtol=1e-10, atol=1e-12)
                or np.allclose(W, np.tril(W), rtol=1e-10, atol=1e-12))


def degree(W: NDArray) -> NDArray:
    """
    Node degree: the sum of each node's connection weights.

    In a weighted graph this is also called node strength; in a binary graph
    it is the number of neighbours. Self-loops (the diagonal) are ignored.
    How ``W`` is read:

    - symmetric: an undirected graph; the degree is the row sum.
    - triangular (one side of the diagonal only): an undirected graph stored
      once; the degree is the row sum plus the column sum.
    - anything else: a directed graph; the degree is in-degree plus
      out-degree (column sum plus row sum), as in the Brain Connectivity
      Toolbox.

    Parameters
    ----------
    W :
        Weighted adjacency matrix, shape ``(n_nodes, n_nodes)``. Weights are
        assumed non-negative; signed networks are not supported.

    Returns
    -------
    nodal_degree :
        Degree of each node, shape ``(n_nodes,)``.

    Raises
    ------
    ValueError
        If ``W`` is not square or not numeric.

    Examples
    --------
    >>> import numpy as np
    >>> from medusa.graph.degree import degree
    >>> W = np.array([[0., 1., 2.],
    ...               [1., 0., 1.],
    ...               [2., 1., 0.]])
    >>> degree(W)
    array([3., 2., 3.])

    """
    W = np.asarray(W)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError('W matrix must be square')

    if not np.issubdtype(W.dtype, np.number):
        raise ValueError('W matrix contains non-numeric values')

    W = _without_self_loops(W)
    if _is_symmetric(W):
        return np.sum(W, axis=1)
    # Directed graph, or an undirected graph stored as a triangle: in + out
    return np.sum(W, axis=0) + np.sum(W, axis=1)
