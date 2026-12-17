"""A live search: one missing person, one posterior, every report, every call.

``SearchCase`` is the single object both the simulator and the production phone system
drive. It owns the particle filter and planner and turns structured call outcomes into
likelihood updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from searchlight.engine.filter import FilterConfig, TrajectoryParticleFilter
from searchlight.engine.matching import Description
from searchlight.engine.motion import MotionModel, MotionParams
from searchlight.engine.observations import (
    DEFAULT_DETECTION,
    DetectionModel,
    NotSeen,
    ObsKind,
    OfficerSweep,
    Report,
    Seen,
)
from searchlight.engine.planner import Candidate, PlannedCall, Planner
from searchlight.geo.graph import StreetGraph


@dataclass(frozen=True, slots=True)
class Place:
    """A phone-reachable place (shop, gas station...) with a view of the street."""

    place_id: int
    name: str
    category: str
    xy: tuple[float, float]  # view point on the street, metres
    phone: str
    radius_m: float = 35.0
    p_answer: float = 0.7
    p_camera: float = 0.5


@dataclass(frozen=True, slots=True)
class CaseSetup:
    last_seen_xy: tuple[float, float]
    description: Description
    familiar_places_xy: tuple[tuple[float, float], ...] = ()
    reported_at_s: float = 1200.0  # time since last seen when the search starts
    # Town features this person is drawn to (street nodes per feature), e.g. water for
    # a child with autism; used with MotionParams.attractor_share.
    attractors: tuple[tuple[int, ...], ...] = ()


@dataclass(slots=True)
class CallOutcome:
    """Structured result of one conversation, as extracted by the call agent."""

    place_id: int
    t_call: float
    answered: bool
    saw: bool | None = None  # None: answered but unclear
    t_seen: float | None = None
    t_seen_sigma: float = 300.0
    bearing: float | None = None
    reported_attrs: dict[str, str | None] = field(default_factory=dict)
    looked_now: bool = False
    camera_window: tuple[float, float] | None = None  # checked footage covering this
    camera_saw: bool | None = None
    watch_until: float | None = None  # promised to watch and call back until


@dataclass(slots=True)
class Lead:
    xy: tuple[float, float]
    probability: float  # posterior mass within ``radius_m`` now
    radius_m: float


class SearchCase:
    def __init__(
        self,
        graph: StreetGraph,
        places: list[Place],
        setup: CaseSetup,
        *,
        seed: int = 0,
        motion: MotionParams | None = None,
        filter_config: FilterConfig | None = None,
        planner: Planner | None = None,
        detection: dict[ObsKind, DetectionModel] | None = None,
        false_alarm_rate: float = 0.05,
        seen_temper: float = 1.0,
        notseen_temper: float = 1.0,
    ) -> None:
        self.graph = graph
        self.places = {p.place_id: p for p in places}
        self.setup = setup
        self.detection = detection or DEFAULT_DETECTION
        self.false_alarm_rate = false_alarm_rate
        # Tempered ("coarsened") likelihoods: L**temper with temper <= 1 when the
        # witness model is known to be misspecified (Miller & Dunson, JASA 2019).
        # Tuned on training incidents for calibration; see scripts/tune_temper.py.
        self.seen_temper = seen_temper
        self.notseen_temper = notseen_temper
        mp = motion or MotionParams()
        goal_nodes = [graph.nearest_node(xy) for xy in setup.familiar_places_xy]
        if goal_nodes and mp.goal_fraction == 0.0:
            mp = MotionParams(**{**_asdict(mp), "goal_fraction": 0.5})
        self.rng = np.random.default_rng(seed)
        self.pf = TrajectoryParticleFilter(
            MotionModel(graph, mp, setup.attractors),
            setup.last_seen_xy,
            self.rng,
            filter_config,
            goal_nodes or None,
        )
        self.planner = planner or Planner(detection=self.detection)
        self.reports: list[tuple[float, Report]] = []
        self.trace: list[dict[str, float | int | str]] = []
        self.pending_watch: dict[int, tuple[float, float]] = {}  # place -> (start, end)
        self.last_called: dict[int, float] = {}
        self.attempts: dict[int, int] = {}
        self.reached: set[int] = set()  # places where someone answered
        self.pf.advance_to(setup.reported_at_s)

    # ------------------------------------------------------------------ time
    @property
    def t(self) -> float:
        return self.pf.t

    def advance_to(self, t: float) -> None:
        self.pf.advance_to(t)
        self._expire_watches()

    # ------------------------------------------------------------------ evidence
    def apply(self, report: Report) -> float:
        self.reports.append((self.t, report))
        lik = report.likelihood(self.pf)
        # With a learned false-alarm rate, recall likelihoods carry factors shared by
        # every path; divide them out of the evidence so it still says how surprising
        # the report was (and how much probability it moved).
        flat = report.flat(self.pf.false_alarm)
        temper = self.seen_temper if isinstance(report, Seen) else self.notseen_temper
        if temper != 1.0:
            lik = np.power(lik, temper)
            flat = np.power(flat, temper) if flat is not None else None
        prior = self.pf.weights() if flat is not None else None
        evidence = self.pf.update(lik)
        if flat is not None and prior is not None:
            evidence /= float(np.dot(prior, flat))
        if self.pf.resampled:
            self.pf.rejuvenate(self._loglik_since)
        self.trace.append(
            {
                "t": self.t,
                "kind": "seen"
                if isinstance(report, Seen)
                else ("sweep" if isinstance(report, OfficerSweep) else "not_seen"),
                "place": report.place_id,
                # particles the report actually informs (likelihood away from 1)
                "support": int(np.count_nonzero(np.abs(lik - 1.0) > 1e-3)),
                "ess_after": self.pf.last_ess_frac,
                "evidence": evidence,
            }
        )
        return evidence

    def apply_outcome(self, o: CallOutcome) -> list[Report]:
        """Convert one structured call outcome into likelihood updates."""
        self.last_called[o.place_id] = o.t_call
        if o.camera_window is None:  # a camera result is a follow-up, not a new attempt
            self.attempts[o.place_id] = self.attempts.get(o.place_id, 0) + 1
        if not o.answered:
            return []
        self.reached.add(o.place_id)
        place = self.places[o.place_id]
        out: list[Report] = []
        lr = self.setup.description.feature_lr(o.reported_attrs)
        if o.saw is True and o.t_seen is not None:
            out.append(self._seen(place, o.t_seen, o.t_seen_sigma, ObsKind.RECALL, lr, o.bearing))
        elif o.saw is False:
            out.append(
                self._not_seen(
                    place, o.t_call - self.planner.recall_window_s, o.t_call, ObsKind.RECALL
                )
            )
            if o.looked_now:
                out.append(self._not_seen(place, o.t_call - 30.0, o.t_call, ObsKind.LOOK_NOW))
        if o.camera_window is not None and o.camera_saw is not None:
            a, b = o.camera_window
            if o.camera_saw and o.t_seen is not None:
                out.append(self._seen(place, o.t_seen, 60.0, ObsKind.CAMERA, max(lr, 50.0), None))
            elif not o.camera_saw:
                out.append(self._not_seen(place, a, b, ObsKind.CAMERA))
        if o.watch_until is not None:
            self.pending_watch[o.place_id] = (o.t_call, o.watch_until)
        for r in out:
            self.apply(r)
        return out

    def apply_callback_sighting(
        self,
        place_id: int,
        t_seen: float,
        attrs: dict[str, str | None],
        bearing: float | None = None,
        photo_confirmed: bool = False,
    ) -> Report:
        """A watcher (or anyone) calls back in with a sighting."""
        place = self.places[place_id]
        self.pending_watch.pop(place_id, None)
        kind = ObsKind.PHOTO if photo_confirmed else ObsKind.WATCH
        lr = 5_000.0 if photo_confirmed else self.setup.description.feature_lr(attrs)
        r = self._seen(place, t_seen, 60.0 if photo_confirmed else 180.0, kind, lr, bearing)
        self.apply(r)
        return r

    def apply_point_sighting(
        self,
        xy: tuple[float, float],
        t_seen: float,
        lr: float = 20.0,
        sigma: float = 180.0,
        radius_m: float = 40.0,
    ) -> Report:
        """A tip from anywhere (e.g. a resident phoning the police after an alert)."""
        r = Seen(
            -1,
            xy,
            radius_m,
            min(t_seen, self.t),
            sigma,
            ObsKind.WATCH,
            self.detection[ObsKind.WATCH],
            lr,
            self.false_alarm_rate,
            None,
        )
        self.apply(r)
        return r

    def _loglik_since(
        self, hist_xy: NDArray[np.float32], hist_heading: NDArray[np.float32], t_from: float
    ) -> NDArray[np.float64]:
        """Summed (tempered) log-likelihood, per trajectory, of every report whose
        window overlaps ``[t_from, now]``. Used by the resample-move MH test."""
        total = np.zeros(hist_xy.shape[1])
        floor = self.pf.cfg.likelihood_floor
        for _, r in self.reports:
            _, b = r.window
            if b < t_from:
                continue
            temper = self.seen_temper if isinstance(r, Seen) else self.notseen_temper
            lik = r.likelihood_on(hist_xy, hist_heading, self.pf.dt, self.pf.false_alarm)
            total += temper * np.log(np.maximum(lik, floor))
        return total

    def _expire_watches(self) -> None:
        done = [pid for pid, (_, end) in self.pending_watch.items() if end <= self.t]
        for pid in done:
            start, end = self.pending_watch.pop(pid)
            self.apply(self._not_seen(self.places[pid], start, end, ObsKind.WATCH))

    def _seen(
        self, p: Place, t_seen: float, sigma: float, kind: ObsKind, lr: float, bearing: float | None
    ) -> Seen:
        return Seen(
            p.place_id,
            p.xy,
            p.radius_m,
            min(t_seen, self.t),
            sigma,
            kind,
            self.detection[kind],
            lr,
            self.false_alarm_rate,
            bearing,
        )

    def _not_seen(self, p: Place, a: float, b: float, kind: ObsKind) -> NotSeen:
        return NotSeen(
            p.place_id, p.xy, p.radius_m, max(a, 0.0), min(b, self.t), kind, self.detection[kind]
        )

    # ------------------------------------------------------------------ decisions
    def candidates(
        self, retry_after_s: float = 600.0, max_attempts: int = 2, exclude: set[int] | None = None
    ) -> list[Candidate]:
        """Places worth calling now. Each business is reached at most once per search
        (they become watchers); an unanswered call is retried once after 10 minutes."""
        exclude = exclude or set()
        out = []
        for p in self.places.values():
            pid = p.place_id
            if pid in exclude or pid in self.reached or pid in self.pending_watch:
                continue
            if self.attempts.get(pid, 0) >= max_attempts:
                continue
            last = self.last_called.get(pid)
            if last is not None and self.t - last < retry_after_s:
                continue
            out.append(Candidate(pid, p.xy, p.radius_m, p.p_answer, p.p_camera))
        return out

    def plan(
        self, k: int, in_flight: set[int] | None = None, max_radius_m: float | None = None
    ) -> list[PlannedCall]:
        in_flight = in_flight or set()
        cands = self.candidates(exclude=in_flight)
        if max_radius_m is not None:
            c = self.pf.mean()
            cands = [x for x in cands if np.hypot(x.xy[0] - c[0], x.xy[1] - c[1]) <= max_radius_m]
        busy = [
            Candidate(
                p,
                self.places[p].xy,
                self.places[p].radius_m,
                self.places[p].p_answer,
                self.places[p].p_camera,
            )
            for p in in_flight
        ]
        return self.planner.plan(self.pf, cands + busy, k, in_flight=in_flight)

    def best_lead(self, radius_m: float = 150.0) -> Lead:
        xy, mass = self.pf.top_cluster(radius_m)
        return Lead((float(xy[0]), float(xy[1])), mass, radius_m)

    def summary(self) -> dict[str, float]:
        m = self.pf.mean()
        return {
            "t": self.t,
            "mean_x": float(m[0]),
            "mean_y": float(m[1]),
            "r50_m": self.pf.credible_radius(0.5),
            "r90_m": self.pf.credible_radius(0.9),
            "ess": self.pf.ess(),
            "n_reports": float(len(self.reports)),
        }


def _asdict(mp: MotionParams) -> dict[str, float]:
    return {f: getattr(mp, f) for f in mp.__dataclass_fields__}


__all__ = ["CallOutcome", "CaseSetup", "Lead", "Place", "SearchCase"]


def place_array(places: list[Place]) -> NDArray[np.float64]:
    return np.asarray([p.xy for p in places], dtype=np.float64)
