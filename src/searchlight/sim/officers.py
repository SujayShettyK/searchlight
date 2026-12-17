"""Simulated police units: drive along streets to targets, search locally, and find
the person when close enough. Shared by the batch evaluation and the live demo so both
use exactly the same behaviour."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from searchlight.engine.planner import OfficerModel, rate_for_sweep_width
from searchlight.geo.route import StreetRouter, along, length

F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class OfficerConfig:
    # Along streets. Equals the earlier 6 m/s straight-line speed through city traffic
    # times the typical detour of a street route over the straight line, about 1.25 in
    # US cities (Ballou, Rahardja & Sakai 2002; Giacomin & Levinson 2015).
    speed_mps: float = 7.5
    detect_m: float = 40.0
    # Sweep width: 1.8 x the distance at which an officer recognises someone matching
    # the description (Koester et al. 2014, high visibility), taking 30 m from a slow
    # car. No study measures it for police on city streets: an assumption, varied in
    # the sensitivity runs. It means about an 80% chance of spotting the person when
    # driving straight past at the search speed.
    sweep_width_m: float = 54.0
    look_s: float = 2.5  # one look every 19 m at the search speed
    confirmed_find_m: float = 200.0  # photo-confirmed tip: the witness keeps him in view

    @property
    def rate_per_s(self) -> float:
        return rate_for_sweep_width(self.sweep_width_m, self.detect_m, self.speed_mps)

    def model(self) -> OfficerModel:
        """The planner's view of a unit, matching the sweep evidence and the simulation."""
        return OfficerModel(self.speed_mps, self.detect_m, self.rate_per_s, self.look_s)


@dataclass(slots=True)
class Unit:
    xy: F64
    target: F64
    active: bool = False
    confirmed: bool = False
    route: F64 | None = None  # street route to ``route_to``
    route_to: F64 | None = None
    route_len: float = 0.0
    along: float = 0.0  # metres driven along the route
    # (time, x, y, seconds) of every look during the last move: an officer sweep.
    looks: list[tuple[float, float, float, float]] = field(default_factory=list)


def move_officers(
    units: list[Unit],
    t: float,
    dt: float,
    cfg: OfficerConfig,
    truth_at: Callable[[float], F64],
    ipp: tuple[float, float],
    rng: np.random.Generator,
    canvass: bool,
    router: StreetRouter,
) -> bool:
    """Advance every unit along the streets over the ``dt`` seconds ending at ``t``,
    looking every ``cfg.look_s``. Within ``cfg.detect_m`` of the person a look spots
    them with probability 1 - exp(-rate * look). Returns True when found."""
    n = max(1, int(np.ceil(dt / cfg.look_s - 1e-9)))
    h = dt / n
    p_look = 1.0 - float(np.exp(-cfg.rate_per_s * h))
    for u in units:
        u.active = True
        u.looks.clear()
    for j in range(1, n + 1):
        tj = t - dt + j * h
        here = truth_at(tj)
        for u in units:
            if _drive(u, cfg.speed_mps * h, cfg, router, here, ipp, tj, rng, canvass):
                return True
            u.looks.append((tj, float(u.xy[0]), float(u.xy[1]), h))
            if np.hypot(*(here - u.xy)) <= cfg.detect_m and rng.random() < p_look:
                return True
    return False


def _drive(
    u: Unit,
    step: float,
    cfg: OfficerConfig,
    router: StreetRouter,
    here: F64,
    ipp: tuple[float, float],
    t: float,
    rng: np.random.Generator,
    canvass: bool,
) -> bool:
    """Move one unit ``step`` metres along its route; on arrival, search locally or
    (canvass) pick the next sweep point. True if a confirmed tip is found on arrival."""
    for _ in range(4):  # a few arrivals at most per look
        if u.route is None or u.route_to is None or not np.array_equal(u.route_to, u.target):
            u.route = router.route(u.xy, u.target)
            u.route_to, u.route_len, u.along = u.target.copy(), length(u.route), 0.0
        left = u.route_len - u.along
        if left > step:
            u.along += step
            u.xy = along(u.route, u.along)
            return False
        step -= left
        u.along = u.route_len
        u.xy = np.asarray(u.route[-1], dtype=np.float64).copy()
        if u.confirmed:
            if np.hypot(*(here - u.xy)) <= cfg.confirmed_find_m:
                return True
            u.confirmed = False
        # Arrived: search locally, or (canvass) pick the next sweep point.
        if canvass:
            r = rng.uniform(0, min(1.0 * t, 1500.0))
            a = rng.uniform(-np.pi, np.pi)
            u.target = np.asarray(ipp) + r * np.array([np.cos(a), np.sin(a)])
        else:
            a = rng.uniform(-np.pi, np.pi)
            u.target = u.xy + rng.uniform(30, 150) * np.array([np.cos(a), np.sin(a)])
    return False


def nearest_unit(units: list[Unit], xy: tuple[float, float] | F64) -> Unit:
    live = [u for u in units if u.active] or units
    return min(live, key=lambda u: float(np.hypot(*(u.xy - np.asarray(xy)))))


def thompson_targets(
    positions: F64,
    weights: F64,
    n: int,
    rng: np.random.Generator,
    min_sep_m: float = 300.0,
    exclude: list[F64] | None = None,
) -> list[F64]:
    """Probability matching (Thompson 1933): each unit's next target is a draw from the
    posterior over the person's position, with mass near already-assigned targets
    removed so units spread out. Allocates search effort in proportion to belief
    instead of piling every unit onto the single most likely spot."""
    w = np.asarray(weights, dtype=np.float64).copy()
    chosen: list[F64] = []
    for c in exclude or []:
        w[np.hypot(*(positions - c).T) < min_sep_m] = 0.0
    for _ in range(n):
        total = w.sum()
        if total <= 0:
            break
        i = int(rng.choice(len(w), p=w / total))
        target = np.asarray(positions[i], dtype=np.float64).copy()
        chosen.append(target)
        w[np.hypot(*(positions - target).T) < min_sep_m] = 0.0
    return chosen


@dataclass(slots=True)
class SweepBuffer:
    """A unit's looks since the last flush, so a failed search can be fed back into
    the posterior as an ``OfficerSweep``."""

    looks: list[tuple[float, float, float, float]] = field(default_factory=list)

    def add(self, looks: list[tuple[float, float, float, float]]) -> None:
        self.looks.extend(looks)

    def flush(self) -> tuple[tuple[float, float, float, float], ...] | None:
        if not self.looks:
            return None
        out = tuple(self.looks)
        self.looks = []
        return out
