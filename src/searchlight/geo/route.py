"""Routes along the street graph, so police units follow streets instead of cutting
across blocks (where no officer could see anyone).

The graph is OpenStreetMap's walk network, so units may also use paths a car can't:
officers search by car and on foot.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from searchlight.geo.graph import StreetGraph

F64 = NDArray[np.float64]


class StreetRouter:
    """Shortest routes between points on the street graph (both directions allowed)."""

    def __init__(self, graph: StreetGraph) -> None:
        n = graph.n_nodes
        u = graph.edge_u.astype(np.int64)
        v = graph.edge_v.astype(np.int64)
        # One weight per node pair, the shortest of any parallel edges (a sparse matrix
        # would otherwise add duplicates together).
        order = np.argsort(graph.edge_len, kind="stable")
        _, first = np.unique((u * n + v)[order], return_index=True)
        keep = order[first]
        self._adj = csr_matrix((graph.edge_len[keep], (u[keep], v[keep])), shape=(n, n))
        self.node_xy = graph.node_xy
        self._kd = cKDTree(graph.node_xy)

    def nearest_nodes(self, xy: NDArray[np.floating]) -> NDArray[np.int64]:
        """Closest graph node to each point, shape ``(..., 2) -> (...)``."""
        _, idx = self._kd.query(np.asarray(xy, dtype=np.float64))
        return np.asarray(idx, dtype=np.int64)

    def tree(self, xy: F64, limit_m: float = np.inf) -> tuple[int, F64, NDArray[np.int32]]:
        """Shortest-path tree from the node nearest ``xy``: (start node, street distance
        to every node, predecessor of every node). Nodes beyond ``limit_m`` are inf."""
        start = int(self.nearest_nodes(xy))
        dist, pred = dijkstra(
            self._adj, directed=False, indices=start, return_predecessors=True, limit=limit_m
        )
        return start, np.asarray(dist, dtype=np.float64), np.asarray(pred, dtype=np.int32)

    def polyline(self, xy: F64, start: int, pred: NDArray[np.int32], goal: int) -> F64:
        """The route from ``xy`` to node ``goal`` through the tree's start node, as a
        polyline ``(M, 2)``. An unreachable goal gives just the start."""
        nodes = [goal]
        while nodes[-1] != start and pred[nodes[-1]] >= 0:
            nodes.append(int(pred[nodes[-1]]))
        if nodes[-1] != start:
            nodes = [start]
        pts = self.node_xy[np.asarray(nodes[::-1])]
        return np.asarray(
            np.vstack([np.asarray(xy, dtype=np.float64)[None], pts]), dtype=np.float64
        )

    def route(self, xy: F64, target: F64) -> F64:
        """The shortest street route from ``xy`` to the node nearest ``target``."""
        goal = int(self.nearest_nodes(target))
        crow = float(np.hypot(*(self.node_xy[goal] - np.asarray(xy, dtype=np.float64))))
        start, dist, pred = self.tree(xy, limit_m=2.0 * crow + 300.0)  # usually enough
        if not np.isfinite(dist[goal]):
            start, dist, pred = self.tree(xy)
        return self.polyline(xy, start, pred, goal)


_ROUTERS: dict[tuple[int, int, int], StreetRouter] = {}


def router_for(graph: StreetGraph) -> StreetRouter:
    """One router per loaded graph (building one takes a moment on a city graph)."""
    key = (id(graph), graph.n_nodes, graph.n_edges)
    if key not in _ROUTERS:
        _ROUTERS[key] = StreetRouter(graph)
    return _ROUTERS[key]


def along(polyline: F64, s: NDArray[np.floating] | float) -> F64:
    """Points ``s`` metres along a polyline, held at its end: ``(..., 2)``."""
    seg = np.hypot(*np.diff(polyline, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, cum[-1])
    x = np.interp(s, cum, polyline[:, 0])
    y = np.interp(s, cum, polyline[:, 1])
    return np.asarray(np.stack([x, y], axis=-1), dtype=np.float64)


def length(polyline: F64) -> float:
    return float(np.hypot(*np.diff(polyline, axis=0).T).sum())
