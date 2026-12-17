"""Stochastic movement model for a person walking on the street graph.

Each particle is one hypothesis of where the missing person is. A particle walks along
streets at its own speed. At every intersection it picks the next street with a
probability that favours going straight (people with dementia tend to keep going in
one direction and rarely turn back), optionally biased towards a familiar destination
supplied by the family (old home, former workplace). Particles can pause (rest on a
bench, wait at a bus stop) and can stop for good (sit down, enter a building).

Turn choice at a node, arriving on edge ``e`` and leaving on candidate edge ``c``::

    log w(c) = kappa * cos(turn_angle(e, c))
             - uturn_penalty * [c is the reverse of e, and another option exists]
             + beta * cos(bearing(c) - bearing_to_goal)      (goal-directed particles)

Sampling uses the Gumbel-max trick so that all particles at all nodes are sampled in a
single vectorised operation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from searchlight.geo.graph import StreetGraph

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class MotionParams:
    """Parameters of the walking model. Defaults are placeholders until calibrated
    against lost-person-behaviour data (see ``docs/calibration.md``)."""

    speed_median_mps: float = 0.72  # Allali 2016: mild dementia 0.74 +/- 0.19 m/s
    speed_log_sigma: float = 0.27
    turn_kappa: float = 2.0  # calibrated (scripts/calibrate.py)
    uturn_penalty: float = 3.0
    rest_rate_per_min: float = 0.05
    rest_mean_s: float = 180.0  # median across people
    # Between-person variation (log-normal across particles, learned by resampling and
    # Liu-West like speed and the stopping hazard). 0 gives everyone the median.
    rest_mean_log_sigma: float = 0.0  # how long this person's rests last
    turn_kappa_log_sigma: float = 0.0  # how strongly this person keeps going straight
    settle_rate_per_min: float = 0.012  # median across particles (joint fit)
    settle_rate_log_sigma: float = 1.3  # heterogeneity between people
    # Share of particles heading to a destination the family named (split evenly).
    goal_fraction: float = 0.0
    # Share heading to an *unknown* destination: a random point at a log-normally
    # distributed distance in a uniformly random direction. This marginalises over
    # "he was going somewhere, we don't know where" — the straight-line traveller.
    directed_fraction: float = 0.8
    directed_dist_median_m: float = 3200.0
    directed_dist_log_sigma: float = 0.75
    goal_beta: float = 2.5
    goal_arrival_m: float = 30.0
    # Of the particles heading somewhere, the share heading for a known attractor of the
    # town (for a child with autism: water) instead of an unknown destination. Which
    # attractor follows the same distance prior as unknown destinations.
    attractor_share: float = 0.0


# A child with autism who wandered off (scripts/calibrate_autism.py, docs/calibration.md).
# Fixed from evidence: half are heading somewhere (Anderson et al. 2012) and a
# school-age child's walking speed. Fitted to urban ISRID autism finds (Koester 2020):
# distance quartiles 417/930/2018 m vs 400/1000/2100 m, 14% found at water vs 14%.
# The water share is loosely identified: this part of San Francisco has little water.
AUTISM_CHILD = MotionParams(
    speed_median_mps=1.15,
    speed_log_sigma=0.25,
    turn_kappa=2.0,
    settle_rate_per_min=0.008,
    directed_fraction=0.5,
    directed_dist_median_m=6000.0,
    directed_dist_log_sigma=0.75,
    attractor_share=0.9,
)


@dataclass(slots=True)
class ParticleState:
    """Mutable per-particle state, all arrays of length P."""

    edge: I32
    offset: F64
    speed: F64
    rest_left: F64
    stationary: NDArray[np.bool_]
    goal_node: I32
    settle_rate: F64  # per minute
    rest_mean: F64  # seconds, this person's typical rest
    kappa: F64  # this person's turn concentration

    @property
    def size(self) -> int:
        return int(self.edge.shape[0])

    def copy(self) -> ParticleState:
        return ParticleState(
            edge=self.edge.copy(),
            offset=self.offset.copy(),
            speed=self.speed.copy(),
            rest_left=self.rest_left.copy(),
            stationary=self.stationary.copy(),
            goal_node=self.goal_node.copy(),
            settle_rate=self.settle_rate.copy(),
            rest_mean=self.rest_mean.copy(),
            kappa=self.kappa.copy(),
        )

    def take(self, idx: NDArray[np.integer]) -> ParticleState:
        return ParticleState(
            edge=self.edge[idx],
            offset=self.offset[idx],
            speed=self.speed[idx],
            rest_left=self.rest_left[idx],
            stationary=self.stationary[idx],
            goal_node=self.goal_node[idx],
            settle_rate=self.settle_rate[idx],
            rest_mean=self.rest_mean[idx],
            kappa=self.kappa[idx],
        )


@dataclass(slots=True)
class MotionModel:
    graph: StreetGraph
    params: MotionParams = field(default_factory=MotionParams)
    # Attractor features of the town, each as the street nodes that reach it.
    attractors: tuple[tuple[int, ...], ...] = ()
    _succ: I32 = field(init=False, repr=False)
    _base_logw: F64 = field(init=False, repr=False)
    _cos: F64 = field(init=False, repr=False)
    _rev: F64 = field(init=False, repr=False)
    _tree: cKDTree | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self._build_turn_table()

    # ------------------------------------------------------------------ setup
    def _build_turn_table(self) -> None:
        """Padded successor table ``(E, K)`` and base log-weights, fully vectorised."""
        g, p = self.graph, self.params
        k = max(g.max_out_degree, 1)
        deg = np.diff(g.out_ptr)
        v = g.edge_v
        slot = np.arange(k)[None, :]
        valid = slot < deg[v][:, None]
        idx = np.minimum(g.out_ptr[v][:, None] + slot, max(len(g.out_edges) - 1, 0))
        succ = np.where(valid, g.out_edges[idx], -1).astype(np.int32)
        safe = np.where(valid, succ, 0)
        cos = np.cos(g.edge_bearing[safe] - g.edge_bearing[:, None])
        is_rev = (succ == g.edge_rev[:, None]) & (deg[v] > 1)[:, None]
        w = p.turn_kappa * cos - p.uturn_penalty * is_rev
        self._succ = succ
        self._cos, self._rev = cos, is_rev.astype(np.float64)
        self._base_logw = np.where(valid, w, -np.inf)

    def _kdtree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.graph.node_xy)
        return self._tree

    def with_params(self, params: MotionParams) -> MotionModel:
        return MotionModel(self.graph, params, self.attractors)

    # ------------------------------------------------------------------ init
    def init_particles(
        self,
        start_xy: tuple[float, float] | NDArray[np.floating],
        n: int,
        rng: np.random.Generator,
        goal_nodes: list[int] | None = None,
    ) -> ParticleState:
        """All particles start at the last-seen point, heading in a random direction."""
        g, p = self.graph, self.params
        node = g.nearest_node(start_xy)
        outs = g.out_edges_of(node)
        if outs.size == 0:
            raise ValueError("start point snaps to a node with no outgoing streets")
        edge = rng.choice(outs, size=n).astype(np.int32)
        speed = np.exp(np.log(p.speed_median_mps) + p.speed_log_sigma * rng.standard_normal(n))
        goal = np.full(n, -1, dtype=np.int32)
        u = rng.random(n)
        known = u < (p.goal_fraction if goal_nodes else 0.0)
        if known.any() and goal_nodes:
            goal[known] = rng.choice(np.asarray(goal_nodes, dtype=np.int32), int(known.sum()))
        directed = ~known & (rng.random(n) < p.directed_fraction)
        if directed.any() and self.attractors and p.attractor_share > 0:
            idx = np.flatnonzero(directed)
            lure = rng.random(idx.size) < p.attractor_share
            goal[idx[lure]] = self._attractor_destinations(g.node_xy[node], int(lure.sum()), rng)
            directed[idx[lure]] = False
        if directed.any():
            goal[directed] = self._random_destinations(g.node_xy[node], int(directed.sum()), rng)
        return ParticleState(
            edge=edge,
            offset=np.zeros(n),
            speed=speed,
            rest_left=np.zeros(n),
            stationary=np.zeros(n, dtype=bool),
            goal_node=goal,
            settle_rate=(
                np.exp(
                    np.log(p.settle_rate_per_min) + p.settle_rate_log_sigma * rng.standard_normal(n)
                )
                if p.settle_rate_per_min > 0
                else np.zeros(n)
            ),
            rest_mean=self._lognormal(p.rest_mean_s, p.rest_mean_log_sigma, n, rng),
            kappa=self._lognormal(p.turn_kappa, p.turn_kappa_log_sigma, n, rng),
        )

    @staticmethod
    def _lognormal(median: float, sigma: float, n: int, rng: np.random.Generator) -> F64:
        if sigma <= 0:  # no draw, so the random stream matches the shared-value model
            return np.full(n, median)
        out: F64 = np.exp(np.log(median) + sigma * rng.standard_normal(n))
        return out

    def _attractor_destinations(
        self, origin: F64, n: int, rng: np.random.Generator
    ) -> NDArray[np.int32]:
        """For each particle, an attractor chosen with probability proportional to the
        destination-distance prior (log-normal) at its distance; the goal is the
        attractor's street node nearest to ``origin``."""
        p, xy = self.params, self.graph.node_xy
        near, dist = [], []
        for nodes in self.attractors:
            a = np.asarray(nodes)
            d = np.hypot(*(xy[a] - origin).T)
            near.append(int(a[np.argmin(d)]))
            dist.append(float(max(d.min(), 1.0)))
        d = np.asarray(dist)
        mu, s = np.log(p.directed_dist_median_m), p.directed_dist_log_sigma
        w = np.exp(-((np.log(d) - mu) ** 2) / (2 * s * s)) / d  # log-normal density
        pick = rng.choice(len(near), size=n, p=w / w.sum())
        return np.asarray(near, dtype=np.int32)[pick]

    def _random_destinations(
        self, origin: F64, n: int, rng: np.random.Generator
    ) -> NDArray[np.int32]:
        """Nodes at log-normal distance and uniform bearing from ``origin`` (snapped to
        the nearest street node; points beyond the map edge snap to the boundary)."""
        p = self.params
        d = np.exp(
            np.log(p.directed_dist_median_m) + p.directed_dist_log_sigma * rng.standard_normal(n)
        )
        a = rng.uniform(-np.pi, np.pi, n)
        pts = origin + np.column_stack([d * np.cos(a), d * np.sin(a)])
        _, idx = self._kdtree().query(pts)
        return np.asarray(idx, dtype=np.int32)

    # ------------------------------------------------------------------ dynamics
    def positions(self, s: ParticleState) -> F64:
        return self.graph.edge_point(s.edge, s.offset)

    def headings(self, s: ParticleState) -> F64:
        return self.graph.edge_bearing[s.edge]

    def step(self, s: ParticleState, dt: float, rng: np.random.Generator) -> None:
        """Advance every particle by ``dt`` seconds (in place)."""
        g, p = self.graph, self.params
        n = s.size
        rest_p = 1.0 - np.exp(-p.rest_rate_per_min * dt / 60.0)
        settle_p = 1.0 - np.exp(-s.settle_rate * dt / 60.0)

        resting = s.rest_left > 0
        s.rest_left = np.maximum(s.rest_left - dt, 0.0)
        walking = ~s.stationary & ~resting

        u = rng.random(n)
        settle = walking & (u < settle_p)
        start_rest = walking & ~settle & (u < settle_p + rest_p)
        s.stationary |= settle
        s.rest_left[start_rest] = rng.exponential(s.rest_mean[start_rest])
        walking &= ~settle & ~start_rest

        remaining = np.where(walking, s.speed * dt, 0.0)
        idx = np.flatnonzero(remaining > 0)
        for _ in range(10_000):
            if idx.size == 0:
                break
            e = s.edge[idx]
            off = s.offset[idx] + remaining[idx]
            length = g.edge_len[e]
            done = off <= length
            s.offset[idx[done]] = off[done]
            remaining[idx[done]] = 0.0
            over = idx[~done]
            if over.size == 0:
                break
            remaining[over] = off[~done] - length[~done]
            nxt = self._choose_next(s.edge[over], s.goal_node[over], rng, s.kappa[over])
            dead = nxt < 0
            nxt[dead] = s.edge[over][dead]  # isolated edge: stay put
            s.edge[over] = nxt
            s.offset[over] = 0.0
            self._arrive_at_goal(s, over)
            idx = over[~dead & ~s.stationary[over]]
        else:  # pragma: no cover - defensive
            raise RuntimeError("motion step did not converge")

    def _choose_next(
        self, edge: I32, goal: I32, rng: np.random.Generator, kappa: F64 | None = None
    ) -> I32:
        succ = self._succ[edge]
        if kappa is not None and self.params.turn_kappa_log_sigma > 0:
            logw = np.where(
                succ >= 0,
                kappa[:, None] * self._cos[edge] - self.params.uturn_penalty * self._rev[edge],
                -np.inf,
            )
        else:
            logw = self._base_logw[edge].copy()
        has_goal = goal >= 0
        if has_goal.any():
            g, p = self.graph, self.params
            rows = np.flatnonzero(has_goal)
            at = g.node_xy[g.edge_v[edge[rows]]]
            to = g.node_xy[goal[rows]] - at
            gb = np.arctan2(to[:, 1], to[:, 0])
            valid = succ[rows] >= 0
            cand_b = g.edge_bearing[np.where(valid, succ[rows], 0)]
            logw[rows] += np.where(valid, p.goal_beta * np.cos(cand_b - gb[:, None]), 0.0)
        gumbel = -np.log(-np.log(rng.random(logw.shape) + 1e-300) + 1e-300)
        choice = np.argmax(logw + gumbel, axis=1)
        return succ[np.arange(edge.size), choice].astype(np.int32)

    def _arrive_at_goal(self, s: ParticleState, idx: NDArray[np.int64]) -> None:
        g, p = self.graph, self.params
        sel = idx[s.goal_node[idx] >= 0]
        if sel.size == 0:
            return
        here = g.node_xy[g.edge_u[s.edge[sel]]]
        d = np.hypot(*(here - g.node_xy[s.goal_node[sel]]).T)
        s.stationary[sel[d <= p.goal_arrival_m]] = True


def jitter_speeds(
    s: ParticleState, params: MotionParams, rng: np.random.Generator, scale: float = 0.05
) -> None:
    """Small multiplicative speed perturbation after resampling (keeps diversity)."""
    s.speed *= np.exp(scale * rng.standard_normal(s.size))
    s.speed = np.clip(s.speed, 0.2, 2.0)


__all__ = ["MotionModel", "MotionParams", "ParticleState", "jitter_speeds"]
