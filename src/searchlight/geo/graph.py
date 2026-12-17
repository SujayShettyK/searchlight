"""Compact, array-based street graph for vectorised particle motion.

Every directed street segment is an *edge* with a start node, end node, length and
bearing. Particles live on edges as ``(edge_id, offset_m)``. All arrays are plain
NumPy so that tens of thousands of particles can be advanced in one vectorised step.

Coordinates are metres in a local projected CRS (UTM for real maps).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]


def wrap_angle(a: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Wrap angles to (-pi, pi]."""
    return np.asarray((np.asarray(a) + np.pi) % (2 * np.pi) - np.pi, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class StreetGraph:
    """Directed street graph stored as flat arrays.

    Attributes:
        node_xy: ``(N, 2)`` node coordinates in metres.
        edge_u, edge_v: ``(E,)`` start and end node of each directed edge.
        edge_len: ``(E,)`` edge length in metres (strictly positive).
        edge_bearing: ``(E,)`` direction of travel u->v in radians (0 = +x / east,
            counter-clockwise positive).
        edge_rev: ``(E,)`` index of the reverse edge v->u, or -1 if none.
        out_ptr, out_edges: CSR adjacency; edges leaving node ``n`` are
            ``out_edges[out_ptr[n]:out_ptr[n + 1]]``.
        crs: projected CRS string (for converting back to lat/lon), or ``"local"``.
    """

    node_xy: F64
    edge_u: I32
    edge_v: I32
    edge_len: F64
    edge_bearing: F64
    edge_rev: I32
    out_ptr: I32
    out_edges: I32
    crs: str = "local"

    # ------------------------------------------------------------------ build
    @classmethod
    def from_edge_list(
        cls,
        node_xy: NDArray[np.float64],
        edges: NDArray[np.int64] | list[tuple[int, int]],
        *,
        crs: str = "local",
        min_len_m: float = 0.05,
    ) -> StreetGraph:
        """Build from node coordinates and directed ``(u, v)`` pairs.

        Self-loops, duplicate edges and edges shorter than ``min_len_m`` are dropped.
        Supply both directions for two-way streets (walking networks are two-way).
        """
        node_xy = np.asarray(node_xy, dtype=np.float64)
        e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        e = e[e[:, 0] != e[:, 1]]
        e = np.unique(e, axis=0)
        d = node_xy[e[:, 1]] - node_xy[e[:, 0]]
        length = np.hypot(d[:, 0], d[:, 1])
        keep = length >= min_len_m
        e, d, length = e[keep], d[keep], length[keep]

        u = e[:, 0].astype(np.int32)
        v = e[:, 1].astype(np.int32)
        bearing = np.arctan2(d[:, 1], d[:, 0])

        # Reverse-edge lookup via a hash of (u, v).
        n = node_xy.shape[0]
        key = u.astype(np.int64) * n + v
        rkey = v.astype(np.int64) * n + u
        order = np.argsort(key)
        pos = np.searchsorted(key[order], rkey)
        pos = np.clip(pos, 0, len(key) - 1)
        found = key[order][pos] == rkey
        rev = np.where(found, order[pos], -1).astype(np.int32)

        # CSR of outgoing edges.
        by_u = np.argsort(u, kind="stable").astype(np.int32)
        counts = np.bincount(u, minlength=n)
        out_ptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts, out=out_ptr[1:])

        return cls(
            node_xy=node_xy,
            edge_u=u,
            edge_v=v,
            edge_len=length,
            edge_bearing=bearing,
            edge_rev=rev,
            out_ptr=out_ptr,
            out_edges=by_u,
            crs=crs,
        )

    @classmethod
    def grid(cls, nx: int, ny: int, spacing_m: float = 100.0) -> StreetGraph:
        """A two-way Manhattan grid; used in tests and toy simulations."""
        xs, ys = np.meshgrid(np.arange(nx) * spacing_m, np.arange(ny) * spacing_m)
        node_xy = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
        idx = np.arange(nx * ny).reshape(ny, nx)
        pairs: list[tuple[int, int]] = []
        for j in range(ny):
            for i in range(nx):
                if i + 1 < nx:
                    pairs += [(idx[j, i], idx[j, i + 1]), (idx[j, i + 1], idx[j, i])]
                if j + 1 < ny:
                    pairs += [(idx[j, i], idx[j + 1, i]), (idx[j + 1, i], idx[j, i])]
        return cls.from_edge_list(node_xy, pairs)

    # ------------------------------------------------------------------ query
    @property
    def n_nodes(self) -> int:
        return int(self.node_xy.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_u.shape[0])

    @property
    def max_out_degree(self) -> int:
        return int(np.diff(self.out_ptr).max(initial=0))

    def out_edges_of(self, node: int) -> I32:
        return self.out_edges[self.out_ptr[node] : self.out_ptr[node + 1]]

    def edge_point(self, edge: NDArray[np.integer], offset: NDArray[np.floating]) -> F64:
        """Coordinates of points ``offset`` metres along ``edge`` (vectorised)."""
        a = self.node_xy[self.edge_u[edge]]
        b = self.node_xy[self.edge_v[edge]]
        t = np.clip(np.asarray(offset, dtype=np.float64) / self.edge_len[edge], 0.0, 1.0)
        return np.asarray(a + (b - a) * t[..., None], dtype=np.float64)

    def nearest_node(self, xy: NDArray[np.floating] | tuple[float, float]) -> int:
        d = self.node_xy - np.asarray(xy, dtype=np.float64)
        return int(np.argmin(np.einsum("ij,ij->i", d, d)))

    def nearest_edge(self, xy: NDArray[np.floating] | tuple[float, float]) -> tuple[int, float]:
        """Closest directed edge and the offset of the projection onto it."""
        p = np.asarray(xy, dtype=np.float64)
        a = self.node_xy[self.edge_u]
        ab = self.node_xy[self.edge_v] - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / (self.edge_len**2), 0.0, 1.0)
        proj = a + ab * t[:, None]
        d2 = np.einsum("ij,ij->i", proj - p, proj - p)
        e = int(np.argmin(d2))
        return e, float(t[e] * self.edge_len[e])

    def bounds(self) -> tuple[float, float, float, float]:
        mn = self.node_xy.min(axis=0)
        mx = self.node_xy.max(axis=0)
        return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            node_xy=self.node_xy,
            edge_u=self.edge_u,
            edge_v=self.edge_v,
            edge_len=self.edge_len,
            edge_bearing=self.edge_bearing,
            edge_rev=self.edge_rev,
            out_ptr=self.out_ptr,
            out_edges=self.out_edges,
            crs=np.array(self.crs),
        )

    @classmethod
    def load(cls, path: str | Path) -> StreetGraph:
        z = np.load(path, allow_pickle=False)
        return cls(
            node_xy=z["node_xy"],
            edge_u=z["edge_u"],
            edge_v=z["edge_v"],
            edge_len=z["edge_len"],
            edge_bearing=z["edge_bearing"],
            edge_rev=z["edge_rev"],
            out_ptr=z["out_ptr"],
            out_edges=z["out_edges"],
            crs=str(z["crs"]),
        )
