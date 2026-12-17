"""Ground-truth walker for simulated incidents.

Deliberately *not* the filter's motion model: different mechanics (exact shortest-path
following toward a hidden destination, with random detours) and wider parameter ranges.
If the evaluation used the filter's own model to generate the truth it would grade the
engine on its own assumptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from searchlight.geo.graph import StreetGraph

F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TruthParams:
    speed_mps: float
    mode: str  # "goal", "water" (a goal at water) or "drift"
    kappa: float
    detour_prob: float
    rest_rate_per_min: float
    rest_mean_s: float
    settle_rate_per_min: float
    goal_node: int  # -1 for drift

    @staticmethod
    def sample(graph: StreetGraph, start: int, rng: np.random.Generator) -> TruthParams:
        # Calibrated to published dementia data (docs/calibration.md), but with
        # mechanics independent of the engine's motion model.
        mode = "goal" if rng.random() < 0.5 else "drift"
        goal = -1
        if mode == "goal":
            d = np.hypot(*(graph.node_xy - graph.node_xy[start]).T)
            ring = np.flatnonzero((d > 500) & (d < 3500))
            goal = int(rng.choice(ring)) if ring.size else -1
            mode = "goal" if goal >= 0 else "drift"
        speed = float(np.clip(np.exp(np.log(0.72) + 0.27 * rng.standard_normal()), 0.3, 1.3))
        return TruthParams(
            speed_mps=speed,
            mode=mode,
            kappa=float(rng.uniform(1.5, 5.0)),
            detour_prob=float(rng.uniform(0.05, 0.25)),
            rest_rate_per_min=float(rng.uniform(0.01, 0.08)),
            rest_mean_s=float(rng.uniform(60.0, 600.0)),
            settle_rate_per_min=float(np.exp(rng.uniform(np.log(0.002), np.log(0.04)))),
            goal_node=goal,
        )

    @staticmethod
    def sample_child(
        graph: StreetGraph,
        start: int,
        rng: np.random.Generator,
        water: Sequence[Sequence[int]],
        cal: ChildTruthCal | None = None,
    ) -> TruthParams:
        """A child with autism who wandered off (docs/calibration.md). Half head
        somewhere (Anderson et al. 2012). Of those, a share make for water, nearer water
        more often; the rest head for a destination of their own; the other half
        wander. Mechanics differ from the engine's: shortest paths to a hidden goal,
        exponential distance preference for water, uniform ring for other goals."""
        c = cal or CHILD_TRUTH
        o = graph.node_xy[start]
        mode, goal = "drift", -1
        if rng.random() < 0.5:
            if water and rng.random() < c.water_share:
                near, dist = [], []
                for nodes in water:
                    a = np.asarray(nodes)
                    d = np.hypot(*(graph.node_xy[a] - o).T)
                    near.append(int(a[np.argmin(d)]))
                    dist.append(float(d.min()))
                w = np.exp(-np.asarray(dist) / c.water_scale_m)
                goal, mode = near[int(rng.choice(len(near), p=w / w.sum()))], "water"
            else:
                d = np.hypot(*(graph.node_xy - o).T)
                ring = np.flatnonzero((d > 300) & (d < c.goal_max_m))
                if ring.size:
                    goal, mode = int(rng.choice(ring)), "goal"
        speed = float(np.clip(np.exp(np.log(1.15) + 0.25 * rng.standard_normal()), 0.6, 1.9))
        lo, hi = np.log(c.settle_median_per_min / 4), np.log(c.settle_median_per_min * 4)
        return TruthParams(
            speed_mps=speed,
            mode=mode,
            kappa=float(rng.uniform(1.5, 5.0)),
            detour_prob=float(rng.uniform(0.05, 0.25)),
            rest_rate_per_min=float(rng.uniform(0.01, 0.08)),
            rest_mean_s=float(rng.uniform(60.0, 600.0)),
            settle_rate_per_min=float(np.exp(rng.uniform(lo, hi))),
            goal_node=goal,
        )


@dataclass(frozen=True, slots=True)
class ChildTruthCal:
    """Calibrated by scripts/calibrate_child_truth.py to urban ISRID autism finds."""

    water_share: float  # of children heading somewhere, the share making for water
    water_scale_m: float  # preference for nearer water: weight exp(-distance / scale)
    goal_max_m: float  # other destinations: uniform in a ring 300 m to this
    settle_median_per_min: float  # stopping for good (log-uniform, x/4 to x4)


# Fit (150 walks, 2 h): distance quartiles 484/1096/1996 m vs 400/1000/2100 m (Koester
# 2020, urban autism), 14% at water vs 14%. Unlike the engine's prior (water share 0.9,
# log-normal distance preference), so the engine is graded against a different model.
CHILD_TRUTH = ChildTruthCal(
    water_share=0.4, water_scale_m=2500.0, goal_max_m=5000.0, settle_median_per_min=0.008
)


@dataclass(frozen=True, slots=True)
class Trajectory:
    """Truth sampled every ``dt`` seconds from t=0 (last seen)."""

    dt: float
    xy: F64  # (T, 2)
    heading: F64  # (T,)
    params: TruthParams

    def at(self, t: float) -> F64:
        i = int(np.clip(round(t / self.dt), 0, len(self.xy) - 1))
        return np.asarray(self.xy[i], dtype=np.float64)

    def heading_at(self, t: float) -> float:
        i = int(np.clip(round(t / self.dt), 0, len(self.heading) - 1))
        return float(self.heading[i])

    def time_in_view(self, xy: tuple[float, float], radius: float, a: float, b: float) -> float:
        i0 = int(np.clip(np.floor(max(a, 0) / self.dt), 0, len(self.xy)))
        i1 = int(np.clip(np.ceil(b / self.dt), 0, len(self.xy)))
        if i1 <= i0:
            return 0.0
        d = np.hypot(*(self.xy[i0:i1] - np.asarray(xy)).T)
        return float((d <= radius).sum() * self.dt)

    def closest_time(
        self, xy: tuple[float, float], radius: float, a: float, b: float
    ) -> float | None:
        i0 = int(np.clip(np.floor(max(a, 0) / self.dt), 0, len(self.xy)))
        i1 = int(np.clip(np.ceil(b / self.dt), 0, len(self.xy)))
        if i1 <= i0:
            return None
        d = np.hypot(*(self.xy[i0:i1] - np.asarray(xy)).T)
        inside = np.flatnonzero(d <= radius)
        if inside.size == 0:
            return None
        return float((i0 + inside[np.argmin(d[inside])]) * self.dt)


def simulate_truth(
    graph: StreetGraph,
    start_xy: tuple[float, float],
    duration_s: float,
    rng: np.random.Generator,
    params: TruthParams | None = None,
    dt: float = 5.0,
) -> Trajectory:
    start = graph.nearest_node(start_xy)
    p = params or TruthParams.sample(graph, start, rng)
    dist_to_goal: F64 | None = None
    if p.mode in ("goal", "water"):
        m = csr_matrix((graph.edge_len, (graph.edge_u, graph.edge_v)), shape=(graph.n_nodes,) * 2)
        dist_to_goal = np.asarray(dijkstra(m.T, indices=p.goal_node), dtype=np.float64)

    outs = graph.out_edges_of(start)
    edge = int(rng.choice(outs))
    offset = 0.0
    rest_left = 0.0
    stopped = False
    n = int(np.ceil(duration_s / dt)) + 1
    xy = np.zeros((n, 2))
    heading = np.zeros(n)
    rest_p = 1 - np.exp(-p.rest_rate_per_min * dt / 60)
    settle_p = 1 - np.exp(-p.settle_rate_per_min * dt / 60)

    for i in range(n):
        xy[i] = graph.edge_point(np.array([edge]), np.array([offset]))[0]
        heading[i] = graph.edge_bearing[edge]
        if stopped:
            continue
        if rest_left > 0:
            rest_left -= dt
            continue
        u = rng.random()
        if u < settle_p:
            stopped = True
            continue
        if u < settle_p + rest_p:
            rest_left = rng.exponential(p.rest_mean_s)
            continue
        remaining = p.speed_mps * dt
        while remaining > 0:
            left = graph.edge_len[edge] - offset
            if remaining <= left:
                offset += remaining
                break
            remaining -= left
            v = int(graph.edge_v[edge])
            if dist_to_goal is not None and v == p.goal_node:
                stopped = True
                offset = graph.edge_len[edge]
                break
            edge = _next_edge(graph, edge, v, p, dist_to_goal, rng)
            offset = 0.0
    return Trajectory(dt, xy, heading, p)


def _next_edge(
    graph: StreetGraph,
    edge: int,
    v: int,
    p: TruthParams,
    dist_to_goal: F64 | None,
    rng: np.random.Generator,
) -> int:
    cand = graph.out_edges_of(v)
    rev = graph.edge_rev[edge]
    if cand.size > 1:
        cand = cand[cand != rev]
    if dist_to_goal is not None and rng.random() >= p.detour_prob:
        cost = graph.edge_len[cand] + dist_to_goal[graph.edge_v[cand]]
        return int(cand[np.argmin(cost)])
    turn = graph.edge_bearing[cand] - graph.edge_bearing[edge]
    w = np.exp(p.kappa * np.cos(turn))
    return int(rng.choice(cand, p=w / w.sum()))
