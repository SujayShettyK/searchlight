"""Run one simulated incident end to end under a given search strategy.

Strategies (all share the same truth, witnesses and officers for a given seed, so
comparisons are paired):

* ``canvass``      officers search outward from the last-seen point; no phone alerts.
* ``broadcast``    today's method: one-way recorded alert to every number within a mile
                   (businesses and homes); listeners may phone the police; officers
                   respond to tips, otherwise canvass.
* ``searchlight``  two-way AI calls chosen by the planner; every outcome updates the
                   posterior; officers go to the highest-probability areas.
* ``broadcast_bayes`` ablation: the one-way broadcast, but tips feed the same Bayesian
                   posterior and officers follow it. Isolates the value of two-way calls
                   from the value of probabilistic officer guidance.
* ``combined``     searchlight plus the one-way broadcast.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from searchlight.engine.case import CaseSetup, Place, SearchCase
from searchlight.engine.filter import FilterConfig
from searchlight.engine.matching import BASE_RATES
from searchlight.engine.observations import OfficerSweep
from searchlight.engine.planner import Planner, plan_officers
from searchlight.engine.subjects import SUBJECTS
from searchlight.geo.graph import StreetGraph
from searchlight.geo.route import router_for
from searchlight.sim.officers import (
    OfficerConfig,
    SweepBuffer,
    Unit,
    move_officers,
    thompson_targets,
)
from searchlight.sim.truth import Trajectory, TruthParams, simulate_truth
from searchlight.sim.world import Event, World

STRATEGIES = ("canvass", "broadcast", "broadcast_bayes", "searchlight", "combined")


@dataclass(frozen=True, slots=True)
class IncidentConfig:
    report_delay_s: float = 1200.0  # family searched ~15 min, then called police
    system_delay_s: float = 120.0  # case entered into Searchlight
    broadcast_delay_s: float = 600.0  # one-way alert set up by a technician
    officer_delay_s: float = 480.0
    n_officers: int = 2
    # Police units: speed along streets, sight distance, sweep width (sim/officers.py).
    officers: OfficerConfig = field(default_factory=OfficerConfig)
    lines: int = 40  # simultaneous calls
    cps: float = 1.0  # Twilio default calls per second
    plan_every_s: float = 60.0
    officer_every_s: float = 60.0
    # "plan": routes chosen for the best chance of spotting him over the next
    # ``officer_horizon_s`` (engine/planner.py). "thompson": the earlier random draws.
    officer_policy: str = "plan"
    officer_horizon_s: float = 300.0
    # How often the belief is scored against the truth (calibration and mass near him).
    check_every_s: float = 600.0
    # Engine motion parameters to change for this run, e.g. (("rest_mean_log_sigma", 0.8),).
    motion_overrides: tuple[tuple[str, float], ...] = ()
    horizon_s: float = 4 * 3600.0
    step_s: float = 15.0
    n_particles: int = 4000
    broadcast_radius_m: float = 1609.0
    broadcast_homes: int = 800
    broadcast_home_answer: float = 0.35
    broadcast_watch_s: float = 3600.0
    ipp_max_from_centre_m: float = 600.0
    seen_temper: float = 1.0
    notseen_temper: float = 1.0
    subject: str = "dementia"  # a key of engine.subjects.SUBJECTS
    # Mistaken sightings (engine/matching.py, engine/observations.py): how often a
    # mistaken report matches the description, and the prior of the learned
    # false-alarm rate. (0.0, None) is the earlier engine; see docs/method.md.
    clutter_match: float = 0.5
    false_alarm_prior: tuple[float, float] | None = (0.05, 1.0)

    @staticmethod
    def for_subject(kind: str, **overrides: float) -> IncidentConfig:
        """Defaults for a subject kind (its report delay), with overrides."""
        cfg = replace(IncidentConfig(), subject=kind, report_delay_s=SUBJECTS[kind].report_delay_s)
        return replace(cfg, **overrides)  # type: ignore[arg-type]


@dataclass(slots=True)
class IncidentResult:
    strategy: str
    seed: int
    found: bool
    t_found_s: float  # since last seen; horizon if not found
    calls: int
    minutes: float
    tips: int
    sightings_true: int
    truth_mode: str
    true_reports: int = 0
    false_reports: int = 0
    cost_usd: float = 0.0
    # Calibration: at each checkpoint, posterior probability that the person is at
    # least as close to the posterior mean as the truth is. Uniform if calibrated.
    pit: list[float] = field(default_factory=list)
    # Diagnostics (simulation knows the truth): per checkpoint, distance from the
    # truth to the nearest particle and posterior mass within 150 m of the truth;
    # per sighting update, support / ESS and whether the sighting was real.
    near_m: list[float] = field(default_factory=list)
    mass150: list[float] = field(default_factory=list)
    seen_updates: list[dict[str, float | int | str | bool]] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def _pick(rng: np.random.Generator, attr: str) -> str:
    t = BASE_RATES[attr]
    p = np.array(list(t.values()))
    return str(rng.choice(list(t), p=p / p.sum()))


def _subject(rng: np.random.Generator) -> dict[str, str]:
    return {
        "sex": _pick(rng, "sex"),
        "age_band": "75_plus" if rng.random() < 0.7 else "60_74",
        "top_color": _pick(rng, "top_color"),
        "headwear": _pick(rng, "headwear"),
        "walking_aid": "cane" if rng.random() < 0.15 else "none",
    }


def _child_subject(rng: np.random.Generator) -> dict[str, str]:
    # Autism is diagnosed about four times as often in boys (CDC ADDM, 2023: 3.8 to 1).
    return {
        "sex": "male" if rng.random() < 0.8 else "female",
        "age_band": "child",
        "top_color": _pick(rng, "top_color"),
        "headwear": _pick(rng, "headwear"),
    }


Attractors = Mapping[str, tuple[tuple[int, ...], ...]]


def make_incident(
    graph: StreetGraph, seed: int, cfg: IncidentConfig, attractors: Attractors | None = None
) -> tuple[Trajectory, dict[str, str], tuple[float, float], tuple[tuple[float, float], ...]]:
    """The truth (the person's real walk), who they are, the last-seen point and the
    places the family names. ``attractors`` are the town's (osm.load_attractors)."""
    rng = np.random.default_rng(seed)
    c = graph.node_xy.mean(axis=0)
    near = np.flatnonzero(np.hypot(*(graph.node_xy - c).T) < cfg.ipp_max_from_centre_m)
    start = graph.node_xy[int(rng.choice(near))]
    ipp = (float(start[0]), float(start[1]))
    if cfg.subject == "dementia":
        truth = simulate_truth(graph, ipp, cfg.horizon_s, rng)
        subject = _subject(rng)
    else:
        model = SUBJECTS[cfg.subject]
        drawn_to = (attractors or {}).get(model.attractor or "", ())
        params = TruthParams.sample_child(graph, graph.nearest_node(ipp), rng, drawn_to)
        truth = simulate_truth(graph, ipp, cfg.horizon_s, rng, params=params)
        subject = _child_subject(rng)
    familiar: list[tuple[float, float]] = []
    # Heading somewhere: half the families name the place (for a child, often the water).
    if truth.params.mode in ("goal", "water") and rng.random() < 0.5:
        g = graph.node_xy[truth.params.goal_node]
        familiar.append((float(g[0]), float(g[1])))
    if rng.random() < 0.4:  # family names a place that turns out to be irrelevant
        decoy = graph.node_xy[int(rng.integers(graph.n_nodes))]
        familiar.append((float(decoy[0]), float(decoy[1])))
    return truth, subject, ipp, tuple(familiar)


def run_incident(
    graph: StreetGraph,
    places: list[Place],
    seed: int,
    strategy: str,
    cfg: IncidentConfig | None = None,
    attractors: Attractors | None = None,
) -> IncidentResult:
    cfg = cfg or IncidentConfig()
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    model = SUBJECTS[cfg.subject]
    drawn_to = (attractors or {}).get(model.attractor or "", ())
    truth, subject, ipp, familiar = make_incident(graph, seed, cfg, attractors)
    world = World(places, truth, subject, np.random.default_rng(seed * 7919 + 1), model=model)
    rng = np.random.default_rng(seed * 104729 + 3)
    uses_ai = strategy in ("searchlight", "combined")  # places two-way calls
    uses_case = uses_ai or strategy == "broadcast_bayes"  # keeps a posterior
    uses_broadcast = strategy in ("broadcast", "broadcast_bayes", "combined")
    by_id = {p.place_id: p for p in places}
    log: list[str] = []

    t = cfg.report_delay_s
    case: SearchCase | None = None
    if uses_case:
        case = SearchCase(
            graph,
            places,
            CaseSetup(
                ipp,
                model.describe(subject, cfg.clutter_match),
                familiar,
                reported_at_s=t,
                attractors=drawn_to,
            ),
            seed=seed,
            motion=replace(model.motion, **dict(cfg.motion_overrides)),
            filter_config=FilterConfig(
                n_particles=cfg.n_particles,
                dt_s=cfg.step_s,
                horizon_s=cfg.horizon_s + 60,
                false_alarm_prior=cfg.false_alarm_prior,
            ),
            planner=Planner(watch_window_s=1200.0),
            seen_temper=cfg.seen_temper,
            notseen_temper=cfg.notseen_temper,
        )

    events: list[Event] = []
    broadcast_n = 0
    if uses_broadcast:
        pts = [
            p.xy
            for p in places
            if np.hypot(p.xy[0] - ipp[0], p.xy[1] - ipp[1]) <= cfg.broadcast_radius_m
        ]
        biz = world.broadcast_watchers(
            pts, 35.0, 0.6, t + cfg.broadcast_delay_s, cfg.broadcast_watch_s, 0.8, 0.6
        )
        homes = _street_points(graph, ipp, cfg.broadcast_radius_m, cfg.broadcast_homes, rng)
        res = world.broadcast_watchers(
            homes,
            25.0,
            cfg.broadcast_home_answer,
            t + cfg.broadcast_delay_s,
            cfg.broadcast_watch_s,
            0.5,
            0.5,
        )
        for e in biz + res:
            heapq.heappush(events, e)
        broadcast_n = len(pts) + len(homes)
        world.calls_placed += broadcast_n

    router = router_for(graph)
    units = [Unit(np.array(ipp), np.array(ipp)) for _ in range(cfg.n_officers)]
    sweeps = [SweepBuffer() for _ in units]
    officers_at = t + cfg.officer_delay_s
    in_flight: dict[int, float] = {}
    next_plan = t + cfg.system_delay_s
    # First officer cycle on the same grid as before: the first planning-grid time at
    # or after the officers arrive (keeps evaluated behaviour unchanged).
    lag = max(0.0, officers_at - next_plan)
    next_officer = next_plan + np.ceil(lag / cfg.officer_every_s) * cfg.officer_every_s
    tips = sightings_true = 0
    pit: list[float] = []
    near_m: list[float] = []
    mass150: list[float] = []
    next_check = t + cfg.check_every_s

    def seen_trace() -> list[dict[str, float | int | str | bool]]:
        if case is None:
            return []
        out: list[dict[str, float | int | str | bool]] = []
        for e in case.trace:
            if e["kind"] != "seen":
                continue
            pid = int(e["place"])
            # Callbacks, camera hits and alert tips only occur when the person was
            # really there; recall sightings may be false alarms.
            real = world.report_truth.get(pid, True) if pid >= 0 else True
            out.append({**e, "real": real})
        return out

    def result(found: bool, t_found: float) -> IncidentResult:
        ai_calls = world.calls_placed - (broadcast_n if uses_broadcast else 0)
        cost = world.minutes_billed * (0.07 + 0.014) + ai_calls * 0.0075
        if uses_broadcast:
            cost += broadcast_n * 0.5 * 0.014  # ~30 s recorded message each
        return IncidentResult(
            strategy,
            seed,
            found,
            t_found,
            world.calls_placed,
            world.minutes_billed,
            tips,
            sightings_true,
            truth.params.mode,
            world.true_reports,
            world.false_reports,
            cost,
            pit,
            near_m,
            mass150,
            seen_trace(),
            log,
        )

    def dispatch(xy: tuple[float, float] | np.ndarray, confirmed: bool = False) -> None:
        live = [u for u in units if u.active] or units
        u = min(live, key=lambda u: float(np.hypot(*(u.xy - np.asarray(xy)))))
        u.target = np.asarray(xy, dtype=float)
        u.confirmed = confirmed

    while t < cfg.horizon_s:
        t += cfg.step_s
        if case is not None:
            case.advance_to(t)

        while events and events[0].t <= t:
            e = heapq.heappop(events)
            if e.kind == "call_done":
                in_flight.pop(e.place_id, None)
                if case is not None and e.outcome is not None:
                    case.apply_outcome(e.outcome)
                    if e.outcome.saw:
                        tips += 1
                        log.append(f"{t / 60:6.1f}m sighting reported by {by_id[e.place_id].name}")
            elif e.kind == "camera" and case is not None and e.outcome is not None:
                case.apply_outcome(e.outcome)
                if e.outcome.camera_saw:
                    tips += 1
                    log.append(f"{t / 60:6.1f}m camera hit at {by_id[e.place_id].name}")
            elif e.kind == "callback":
                tips += 1
                sightings_true += 1
                if e.place_id >= 0:
                    xy = by_id[e.place_id].xy
                    if case is not None:
                        case.apply_callback_sighting(
                            e.place_id, e.t_seen, e.attrs, e.bearing, e.photo
                        )
                    log.append(
                        f"{t / 60:6.1f}m callback from {by_id[e.place_id].name}"
                        f"{' with photo' if e.photo else ''}"
                    )
                    dispatch(xy, confirmed=e.photo)
                else:  # one-way-alert tip phoned to police
                    sx, sy = (float(v) for v in str(e.attrs["_xy"]).split(","))
                    log.append(f"{t / 60:6.1f}m police tip from alert listener")
                    if case is not None:
                        case.apply_point_sighting((sx, sy), e.t_seen)
                    dispatch((sx, sy))

        if case is not None and t >= next_check:
            pos, w = case.pf.positions(), case.pf.weights()
            m = w @ pos
            d_truth = float(np.hypot(*(truth.at(t) - m)))
            pit.append(float(w[np.hypot(*(pos - m).T) <= d_truth].sum()))
            dtr = np.hypot(*(pos - truth.at(t)).T)
            near_m.append(float(dtr.min()))
            mass150.append(float(w[dtr <= 150.0].sum()))
            next_check = t + cfg.check_every_s

        if case is not None and t >= next_plan:
            free = cfg.lines - len(in_flight) if uses_ai else 0
            k = int(min(free, cfg.cps * cfg.plan_every_s))
            reach = case.pf.credible_radius(0.95) + 500.0
            for i, call in enumerate(case.plan(k, set(in_flight), max_radius_m=reach)):
                start = t + i / cfg.cps
                for ev in world.call(call.place_id, start):
                    heapq.heappush(events, ev)
                in_flight[call.place_id] = start
            next_plan = t + cfg.plan_every_s

        # Officers run on their own fixed cycle, independent of call planning.
        if case is not None and t >= officers_at and t >= next_officer:
            # Failed searches are evidence (Koopman/Stone): fold each unit's path
            # since the last cycle into the posterior, then plan each unit's route
            # (engine/planner.py; "thompson" keeps the earlier random draws).
            for buf in sweeps:
                seg = buf.flush()
                if seg is not None:
                    case.apply(OfficerSweep(seg, cfg.officers.detect_m, cfg.officers.rate_per_s))
            free_units = [unit for unit in units if not unit.confirmed]
            if cfg.officer_policy == "thompson":
                held = [unit.target for unit in units if unit.confirmed]
                targets = thompson_targets(
                    case.pf.positions(), case.pf.weights(), len(free_units), rng, 300.0, held
                )
            else:
                plan = plan_officers(
                    case.pf.rollout(cfg.officer_horizon_s, seed=int(rng.integers(2**63))),
                    case.pf.weights(),
                    [unit.xy for unit in free_units],
                    [(unit.xy, unit.target) for unit in units if unit.confirmed],
                    cfg.officers.model(),
                    cfg.step_s,
                    rng,
                    keep=[unit.target for unit in free_units],
                    router=router,
                )
                targets = plan.targets
            for unit, target in zip(free_units, targets, strict=False):
                unit.target = target
            next_officer = t + cfg.officer_every_s

        if t >= officers_at:
            found = move_officers(
                units, t, cfg.step_s, cfg.officers, truth.at, ipp, rng, not uses_case, router
            )
            if found:
                return result(True, t)
            if case is not None:
                for unit, buf in zip(units, sweeps, strict=True):
                    buf.add(unit.looks)

    return result(False, cfg.horizon_s)


def _street_points(
    graph: StreetGraph, centre: tuple[float, float], radius: float, n: int, rng: np.random.Generator
) -> list[tuple[float, float]]:
    near = np.flatnonzero(np.hypot(*(graph.node_xy - np.asarray(centre)).T) <= radius)
    pick = rng.choice(near, size=min(n, near.size), replace=False)
    return [(float(x), float(y)) for x, y in graph.node_xy[pick]]
