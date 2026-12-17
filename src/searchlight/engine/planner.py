"""Choose which places to call next.

Objective (classical search theory, Koopman/Stone): maximise the probability that the
next batch of calls produces a true sighting. For candidate place m and particle i::

    d[m, i] = p_answer[m] * (1 - (1 - P_recall(past exposure))
                                * (1 - p_camera[m] * P_camera(exposure since last seen))
                                * (1 - P_watch(predicted future exposure)))

so a single call is worth its recall check, its camera check (if the place likely has
one) and the promise to keep watching as the person may walk past *later*. Future
exposure comes from rolling the particle cloud forward.

Batch value ``sum_i w_i * (1 - prod_{m in S} (1 - d[m, i]))`` is monotone submodular,
so greedy selection with multiplicative coverage discounting is within (1 - 1/e) of the
optimum. Calls already in flight discount the weights the same way, which lets the
planner run continuously ("fill each free line with the next best call") instead of in
rigid waves.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from searchlight.engine.exposure import exposure
from searchlight.engine.filter import TrajectoryParticleFilter
from searchlight.engine.observations import DEFAULT_DETECTION, DetectionModel, ObsKind
from searchlight.geo.route import StreetRouter, along

F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Candidate:
    place_id: int
    xy: tuple[float, float]
    radius_m: float
    p_answer: float
    p_camera: float


@dataclass(frozen=True, slots=True)
class PlannedCall:
    place_id: int
    gain: float  # marginal probability of a true sighting this call adds
    p_detect_any: float  # standalone probability (ignoring other calls)


@dataclass(slots=True)
class Planner:
    recall_window_s: float = 1800.0
    watch_window_s: float = 1800.0
    detection: dict[ObsKind, DetectionModel] | None = None
    # Don't place a call that adds less than this probability of a true sighting:
    # every call costs money and a stranger's attention.
    min_gain: float = 0.002

    def detection_matrix(
        self,
        pf: TrajectoryParticleFilter,
        cands: Sequence[Candidate],
        future: NDArray[np.float32] | None = None,
    ) -> F64:
        det = self.detection or DEFAULT_DETECTION
        xy = np.asarray([c.xy for c in cands], dtype=np.float64)
        r = np.asarray([c.radius_m for c in cands], dtype=np.float64)
        p_ans = np.asarray([c.p_answer for c in cands])[:, None]
        p_cam = np.asarray([c.p_camera for c in cands])[:, None]

        now = pf.t
        recall = det[ObsKind.RECALL].p(pf.past_exposure(xy, r, now - self.recall_window_s, now))
        camera = det[ObsKind.CAMERA].p(pf.past_exposure(xy, r, 0.0, now))
        if future is None:
            future = pf.rollout(self.watch_window_s)
        watch = det[ObsKind.WATCH].p(exposure(future, xy, r, pf.dt))
        miss = (1.0 - recall) * (1.0 - p_cam * camera) * (1.0 - watch)
        return np.asarray(p_ans * (1.0 - miss), dtype=np.float64)

    def plan(
        self,
        pf: TrajectoryParticleFilter,
        cands: Sequence[Candidate],
        k: int,
        in_flight: Iterable[int] = (),
        future: NDArray[np.float32] | None = None,
    ) -> list[PlannedCall]:
        """Pick up to ``k`` new calls. ``cands`` should already exclude places that
        cannot be called (closed, opted out, called recently); ``in_flight`` lists
        place ids currently being called, whose expected coverage is discounted."""
        if k <= 0 or not cands:
            return []
        d = self.detection_matrix(pf, cands, future)
        w = pf.weights().copy()
        ids = [c.place_id for c in cands]
        busy = set(in_flight)
        for row, pid in enumerate(ids):
            if pid in busy:
                w *= 1.0 - d[row]
        available = np.array([pid not in busy for pid in ids])
        standalone = d @ pf.weights()
        chosen: list[PlannedCall] = []
        for _ in range(min(k, int(available.sum()))):
            gains = np.where(available, d @ w, -1.0)
            j = int(np.argmax(gains))
            if gains[j] < self.min_gain:
                break
            chosen.append(PlannedCall(ids[j], float(gains[j]), float(standalone[j])))
            w *= 1.0 - d[j]
            available[j] = False
        return chosen


# ---------------------------------------------------------------- police routes
@lru_cache(maxsize=64)
def rate_for_sweep_width(width_m: float, radius_m: float, speed_mps: float) -> float:
    """Detection rate (per second, while within ``radius_m``) that gives a unit passing
    at ``speed_mps`` the sweep width ``width_m``: the integral over lateral distance x
    of P(spot on one pass) = 1 - exp(-rate * 2 sqrt(R^2 - x^2) / v) (Koopman 1946)."""
    if not 0.0 < width_m < 2.0 * radius_m:
        raise ValueError("the sweep width must be between 0 and twice the radius")
    x = np.linspace(-radius_m, radius_m, 2001)
    chord = 2.0 * np.sqrt(np.maximum(radius_m**2 - x**2, 0.0)) / speed_mps

    def width(rate: float) -> float:
        return float(np.trapezoid(1.0 - np.exp(-rate * chord), x))

    lo, hi = 0.0, 1.0
    while width(hi) < width_m:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if width(mid) < width_m else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass(frozen=True, slots=True)
class OfficerModel:
    """How a unit moves and spots: speed along streets, the distance within which it
    can see the person, and the rate of spotting him while that close, checked once a
    look (the same Koopman model as ``OfficerSweep`` and the simulation, so plans,
    evidence and the simulated truth agree)."""

    speed_mps: float = 7.5
    radius_m: float = 40.0
    rate_per_s: float = 0.15
    look_s: float = 2.5

    @property
    def p_look(self) -> float:
        return float(1.0 - np.exp(-self.rate_per_s * self.look_s))


@dataclass(frozen=True, slots=True)
class OfficerPlan:
    targets: list[F64]  # one drive-to point per free unit
    gains: list[float]  # each unit's marginal chance of spotting him in the horizon
    p_detect: float  # chance the units together spot him within the horizon


def look_positions(future: NDArray[np.float32], dt: float, look_s: float) -> NDArray[np.float32]:
    """The rolled-forward cloud at every look, interpolated between filter steps
    (``future[k]`` is the position k + 1 steps from now): ``(S, P, 2)``."""
    h = future.shape[0]
    n = max(1, round(h * dt / look_s))
    s = np.clip(np.arange(1, n + 1) * look_s / dt - 1.0, 0.0, h - 1)
    k = np.floor(s).astype(np.int64)
    f = (s - k).astype(np.float32)[:, None, None]
    out = future[k] * (1 - f) + future[np.minimum(k + 1, h - 1)] * f
    return np.asarray(out, dtype=np.float32)


def officer_tracks(start: F64, waypoints: F64, looks: int, look_m: float) -> F64:
    """Positions at each of ``looks`` looks for a unit at ``start`` driving straight to
    each waypoint and holding there (open ground, no streets): ``(C, looks, 2)``."""
    d = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2) - start
    dist = np.hypot(d[:, 0], d[:, 1])
    unit = d / np.maximum(dist, 1e-9)[:, None]
    travelled = np.minimum(look_m * np.arange(1, looks + 1)[None, :], dist[:, None])
    return np.asarray(start + unit[:, None, :] * travelled[:, :, None], dtype=np.float64)


def street_tracks(
    router: StreetRouter,
    start: F64,
    tree: tuple[int, F64, NDArray[np.int32]],
    goals: NDArray[np.int64],
    looks: int,
    look_m: float,
) -> F64:
    """Like ``officer_tracks``, but along the shortest streets to each goal node."""
    node, _, pred = tree
    s = look_m * np.arange(1, looks + 1)
    out = np.empty((len(goals), looks, 2))
    for c, g in enumerate(goals):
        out[c] = along(router.polyline(start, node, pred, int(g)), s)
    return out


def miss_probability(looks: NDArray[np.float32], tracks: F64, model: OfficerModel) -> F64:
    """P(unit following each track does not spot particle i): ``(1 - p_look)^(looks
    within radius)``, per track and particle, shape ``(C, P)``."""
    c, n = tracks.shape[0], min(tracks.shape[1], looks.shape[0])
    counts = np.zeros((c, looks.shape[1]), dtype=np.int32)
    r2 = np.float32(model.radius_m**2)
    tr = tracks[:, :n].astype(np.float32)
    for j in range(n):
        d = looks[j][None, :, :] - tr[:, j][:, None, :]
        counts += (np.einsum("cpi,cpi->cp", d, d) <= r2).astype(np.int32)
    return np.asarray(np.power(1.0 - model.p_look, counts), dtype=np.float64)


def plan_officers(
    future: NDArray[np.float32],
    weights: F64,
    free_xy: Sequence[F64],
    held: Sequence[tuple[F64, F64]],
    model: OfficerModel,
    dt: float,
    rng: np.random.Generator,
    n_candidates: int = 96,
    keep: Sequence[F64] | None = None,
    router: StreetRouter | None = None,
    max_particles: int = 1000,
) -> OfficerPlan:
    """Choose where each free unit drives next (optimal search, Koopman/Stone; the
    receding-horizon form used by SAROPS).

    ``future`` is the particle cloud rolled forward over the planning horizon, so the
    plan aims where the person will be, not where he was. A candidate route follows the
    streets to a waypoint (``router``; straight lines when there is none) and holds;
    its value is the chance of spotting him, ``sum_i w_i (1 - (1 - p)^(looks within
    radius))``. Waypoints are interception points: for particles drawn by weight, the
    first future position the unit could reach in time. Units are assigned greedily,
    each against the probability the units before it miss (``held`` units, e.g. ones
    guarding a confirmed tip, go first), which is monotone submodular, so within
    (1 - 1/e) of the best joint plan. ``keep`` adds each unit's current target as a
    candidate so plans don't flap. Above ``max_particles`` the cloud is thinned by
    systematic resampling, which keeps every particle's expected share."""
    h, p, _ = future.shape
    w = np.asarray(weights, dtype=np.float64).copy()
    total = float(w.sum())
    if p > max_particles and total > 0:
        u0 = (rng.random() + np.arange(max_particles)) / max_particles
        pick = np.minimum(np.searchsorted(np.cumsum(w) / total, u0), p - 1)
        future, w, p = future[:, pick], np.full(max_particles, total / max_particles), max_particles
    looks = look_positions(future, dt, model.look_s)
    n_looks, look_m = looks.shape[0], model.speed_mps * model.look_s

    def tracks_to(start: F64, ways: F64) -> F64:
        if router is None:
            return officer_tracks(start, ways, n_looks, look_m)
        tree = router.tree(start)
        return street_tracks(router, start, tree, router.nearest_nodes(ways), n_looks, look_m)

    for xy, target in held:
        tracks = tracks_to(np.asarray(xy, dtype=np.float64), np.asarray(target).reshape(1, 2))
        w *= miss_probability(looks, tracks, model)[0]
    targets: list[F64] = []
    gains: list[float] = []
    horizon_m = model.speed_mps * h * dt
    reach = model.speed_mps * dt * np.arange(1, h + 1)[:, None]
    for u, xy in enumerate(free_xy):
        start = np.asarray(xy, dtype=np.float64)
        q = w / w.sum() if w.sum() > 0 else np.full(p, 1.0 / p)
        idx = rng.choice(p, size=n_candidates, p=q)
        pos = future[:, idx, :].astype(np.float64)
        extra = [] if keep is None or u >= len(keep) else [np.asarray(keep[u]).reshape(2)]
        if router is None:
            d = np.hypot(*(pos - start).transpose(2, 0, 1))
            ok = d <= reach
            k = np.where(ok.any(axis=0), ok.argmax(axis=0), h - 1)
            way = np.vstack([pos[k, np.arange(n_candidates)], start[None], *extra])
            tracks = officer_tracks(start, way, n_looks, look_m)
        else:
            tree = router.tree(start, limit_m=horizon_m + 200.0)
            nodes = router.nearest_nodes(pos)  # (h, C)
            ok = tree[1][nodes] <= reach
            k = np.where(ok.any(axis=0), ok.argmax(axis=0), h - 1)
            goals = np.concatenate(
                [
                    nodes[k, np.arange(n_candidates)],
                    [tree[0]],
                    router.nearest_nodes(np.array(extra).reshape(-1, 2)),
                ]
            )
            way = router.node_xy[goals]
            tracks = street_tracks(router, start, tree, goals, n_looks, look_m)
        miss = miss_probability(looks, tracks, model)
        gain = (1.0 - miss) @ w
        j = int(np.argmax(gain))
        targets.append(np.asarray(way[j], dtype=np.float64).copy())
        gains.append(float(gain[j]) / total if total > 0 else 0.0)
        w *= miss[j]
    p_detect = 1.0 - float(w.sum()) / total if total > 0 else 0.0
    return OfficerPlan(targets, gains, p_detect)
