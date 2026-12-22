import numpy as np
from numpy.typing import NDArray

__all__ = ["path_length"]


def __charpath(
    D: NDArray,
    diagonal_dist: bool | None = None,
    infinite_dist: bool | None = None,
) -> tuple[float, float, NDArray, float, float]:
    """
    Path length, global efficiency and others

    Note: The input distance matrix require distance_wei. Path length is the
    mean of all the nodal path lengths. Infinite paths (disconected nodes) are
    included by default. The parameter infinite_dist may madify this

    Parameters
    ----------
    D : numpy 2D matrix
        Distance matrix. ChannelsXChannels.
    diagonal_dist :
        Distances on the main diagonal. Optional. Default: diagonal_dist = 0
    infinite_dist :
        Include infinite distances in calculations. Optional.
        Default: infinite_dist = 1

    Returns
    -------
    global_pl : int
        Path lenght.
    efficiency : int
        Network efficiency.
    nodal_ecc : numpy array
        Network eccentricity.
    radius : int
        Network radius.
    diameter : int
        Network diameter.

    """
    if np.isnan(D).any():
        raise ValueError('Distance matrix contains NaN values')
    if not diagonal_dist or diagonal_dist == None:
        np.fill_diagonal(D, np.nan)  # Fill diagonal with nans
    if not infinite_dist and not infinite_dist == None:
        D[D == np.inf] = np.nan  # Ignore infinite paths

    Dv = D[np.logical_not(np.isnan(D))]  # Get non-nan values

    # Mean of the rows of D
    global_pl = np.mean(Dv)

    # Efficiency: Mean of the inverse entries of D
    efficiency = np.mean(1. / Dv)

    # Eccentricity of each edge
    nodal_ecc = np.nanmax(D, axis=1)

    # Graph radius
    radius = np.min(nodal_ecc)

    # Graph diameter
    diameter = np.max(nodal_ecc)

    return global_pl, efficiency, nodal_ecc, radius, diameter


def __distance_wei(L: NDArray) -> tuple[NDArray, NDArray]:
    """
    Distance matrix (Dijkstra's algorithm'). Contains the length of the
    shortest path between each pair of nodes.

    Notes: lengths between disconected nodes are set to inf. Lengths on the
    main diagonal are set to 0

    Parameters
    ----------
    L : numpy 2D matrix
        Connection-length matrix THIS IS NOT WEIGHTS MATRIX

    Returns
    -------
    D : numpy 2D matrix
        Distance matrix.
    B : numpy 2D matrix
        Number of edges matrix.
    """
    n = L.shape[0]
    D = np.ones((n, n)) * np.inf  # Distance matrix
    np.fill_diagonal(D, 0)
    B = np.zeros((n, n))  # Number of edges matrix

    for u in range(0, n):
        S = np.ones((1, n), dtype=np.int32)  # Distance permanence placeholder
        L1 = np.copy(L)
        V = [u]
        while 1:
            S[0, V] = 0  # Distance u>V is now permanent
            L1[:, V] = 0  # Remove in-edges
            for v in V:
                T = np.argwhere(L1[np.squeeze(v), :])  # Neighbours of shortest nodes
                d = np.min(np.concatenate((D[u, T[:, 0]][:, np.newaxis], (D[u, v] + L1[v, T[:, 0]])[:, np.newaxis]), axis=1), axis=1)
                wi = np.argmin(np.concatenate((D[u, T[:, 0]][:, np.newaxis], (D[u, v] + L1[v, T[:, 0]])[:, np.newaxis]), axis=1), axis=1)
                D[u, T[:, 0]] = d  # Smallest of old/new path lengths
                ind = T[wi == 1]  # Indices of the lengthed paths
                B[u, ind] = B[u, v] + 1  # Increment number of edges in lengthed paths

            if (D[u, S[0, :].astype(bool)] == 0).all():  # Empty = all nodes reached, Inf = some nodes cannot be reached
                break
            minD = np.min(D[u, S[0, :].astype(bool)])

            if minD == np.inf:  # Empty = all nodes reached, Inf = some nodes cannot be reached
                break

            V = np.argwhere(D[u, :] == minD)

    return D, B


def path_length(
    W: NDArray,
    diagonal_dist: bool | None = None,
    infinite_dist: bool | None = None,
) -> tuple[float, float, NDArray, float, float, NDArray]:
    """
    Calculates the path length and other graph integration parameters

    Note: L must be a connection-length matrix. One way of generating it is
    the inverse of the weight matrix.

    Parameters
    ----------
    W : numpy 2D matrix
        Graph matrix. ChannelsXChannels.
    diagonal_dist :
        Include the main diagonal distances. Optional. Default: 0.
    infinite_dist :
        Include infinite distances in calculations. Optional. Default: 1.

    Returns
    -------
    global_pl : int
        Path lenght.
    efficiency : int
        Network efficiency.
    nodal_ecc : numpy array
        Network eccentricity.
    radius : int
        Network radius.
    diameter : int
        Network diameter.
    nodal_d : numpy 2D matrix
        Shortest distances matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from medusa.graph.path_length import path_length
    >>> W = np.array([[0., 1., 2.],
    ...               [1., 0., 1.],
    ...               [2., 1., 0.]])
    >>> out = path_length(W)
    >>> out[-1].shape
    (3, 3)

    """
    W = np.asarray(W)
    if W.shape[0] != W.shape[1]:
        raise ValueError('W matrix must be square')

    if not np.issubdtype(W.dtype, np.number):
        raise ValueError('W matrix contains non-numeric values')

    if not diagonal_dist == None and not (diagonal_dist == 0 or diagonal_dist == 1
            or diagonal_dist == True or diagonal_dist == False):
        raise ValueError('Variable "diagonal_dist" must be either 0, 1, or bool')

    if not infinite_dist == None and not (infinite_dist == 0 or infinite_dist == 1
            or infinite_dist == True or infinite_dist == False):
        raise ValueError('Variable "infinite_dist" must be either 0, 1, or bool')

    if infinite_dist is not None:
        infinite_dist = bool(infinite_dist)
    if diagonal_dist is not None:
        diagonal_dist = bool(diagonal_dist)

    # Connection lengths: 1/w for each link, 0 (no link) elsewhere
    L = np.divide(1, W, out=np.zeros(W.shape), where=W != 0)
    nodal_d, _ = __distance_wei(L)
    global_pl, efficiency, nodal_ecc, radius, diameter = __charpath(
        np.copy(nodal_d), diagonal_dist, infinite_dist)

    return global_pl, efficiency, nodal_ecc, radius, diameter, nodal_d
