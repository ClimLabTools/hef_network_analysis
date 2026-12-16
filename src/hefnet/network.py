"""Correlation networks and network measures for one window.

Nodes are grid points (flattened in C order, node = row * n_lon + col). Two nodes are
connected if the absolute Pearson correlation of their anomalies is at or above the
(1 - density) quantile of all pairwise absolute correlations in the window.
"""
import igraph as ig
import numpy as np


def correlation_matrix(anomalies):
    """Pearson correlation matrix (N x N, float64) of a (time, lat, lon) anomaly window."""
    T = anomalies.shape[0]
    X = anomalies.reshape(T, -1)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    C = np.corrcoef(X, rowvar=False)
    np.fill_diagonal(C, 0.0)
    return C


def threshold_edges(C, density):
    """Edges (i < j) of the network with the given edge density.

    The threshold is the (1 - density) quantile of |C| over the upper triangle.
    ``C`` is not exactly symmetric in floating point, so a pair is connected if
    |C_ij| or |C_ji| reaches the threshold, as in an undirected graph built from the
    full adjacency matrix. ``C`` is overwritten (absolute values) to save memory;
    peak memory is about 2.2 x the size of C.

    Returns node_i, node_j (int16 arrays, node_i < node_j) and the threshold.
    """
    N = C.shape[0]
    np.abs(C, out=C)
    upper = np.triu(np.ones((N, N), dtype=bool), k=1)
    vals = C[upper]                      # same values and order as C[np.triu_indices(N, 1)]
    threshold = np.quantile(vals, 1 - density)
    del vals
    A = C >= threshold
    A = (A | A.T) & upper
    node_i, node_j = np.nonzero(A)
    return node_i.astype(np.int16), node_j.astype(np.int16), float(threshold)


def degree_from_edges(node_i, node_j, n_nodes):
    """Node degree from an edge list."""
    return np.bincount(node_i, minlength=n_nodes) + np.bincount(node_j, minlength=n_nodes)


def neighbors(node_i, node_j, node, n_nodes):
    """Boolean vector of the nodes connected to ``node``."""
    out = np.zeros(n_nodes, dtype=bool)
    out[node_j[node_i == node]] = True
    out[node_i[node_j == node]] = True
    return out


def network_measures(node_i, node_j, n_nodes, betweenness=True):
    """Degree, local clustering coefficient and betweenness centrality of every node.

    Betweenness is the unnormalized shortest-path betweenness of the unweighted,
    undirected graph. The local clustering coefficient is NaN for nodes with degree < 2.
    Also returns the global transitivity of the graph.
    """
    edges = np.column_stack([node_i, node_j]).astype(np.int64).tolist()
    g = ig.Graph(n=n_nodes, edges=edges, directed=False)
    out = {
        "degree": np.asarray(g.degree(), dtype=np.int32),
        "clustering": np.asarray(g.transitivity_local_undirected(), dtype=np.float64),
        "transitivity": g.transitivity_undirected(),
    }
    if betweenness:
        out["betweenness"] = np.asarray(g.betweenness(directed=False), dtype=np.float64)
    return out
