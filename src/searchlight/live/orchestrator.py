"""Real-time search loop.

Drives the same ``SearchCase`` the simulator evaluates: plans calls, dials them through
a ``Dialer`` (real Twilio calls, or simulated witnesses), folds every outcome into the
posterior, and publishes live state frames to dashboards.

The ``Clock`` maps wall time to case time (seconds since last seen) with a speed factor,
so a demo can run the search faster than real time and drop to 1x while a real person
is on the phone.
"""

from __future__ import annotations

import asyncio
import heapq
import json
import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np
from pyproj import Transformer

from searchlight.engine.case import CallOutcome, Place, SearchCase
from searchlight.engine.observations import OfficerSweep
from searchlight.engine.planner import plan_officers
from searchlight.geo.route import router_for
from searchlight.sim.officers import (
    OfficerConfig,
    SweepBuffer,
    Unit,
    move_officers,
    nearest_unit,
)
from searchlight.sim.world import Event, World

T = TypeVar("T")


def _r(x: float | None) -> float | None:
    return round(x, 4) if x is not None else None


log = logging.getLogger("searchlight.search")


@dataclass
class Clock:
    case_t0: float
    speed: float = 1.0
    wall_t0: float = field(default_factory=time.monotonic)

    def now(self) -> float:
        return self.case_t0 + (time.monotonic() - self.wall_t0) * self.speed

    def set_speed(self, speed: float) -> None:
        self.case_t0, self.wall_t0, self.speed = self.now(), time.monotonic(), speed


class CallStatus(StrEnum):
    DIALING = "dialing"
    TALKING = "talking"
    DONE = "done"
    NO_ANSWER = "no_answer"
    VOICEMAIL = "voicemail"


@dataclass
class CallState:
    place_id: int
    t_start: float
    real: bool
    status: CallStatus = CallStatus.DIALING
    summary: str = ""
    saw: bool | None = None
    p: float | None = None  # the planner's chance this call brings a true sighting


class Dialer(Protocol):
    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None: ...


class SimDialer:
    """Simulated witnesses (statistical model of the world): answers arrive as timed
    events on the case clock."""

    def __init__(self, world: World) -> None:
        self.world = world

    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None:
        await search.submit(self.dial_sync, search, place, t_case)

    def dial_sync(self, search: LiveSearch, place: Place, t_case: float) -> None:
        for ev in self.world.call(place.place_id, t_case):
            search.schedule(ev)


@dataclass
class LiveSearch:
    search_id: str
    case: SearchCase
    clock: Clock
    to_lonlat: Transformer
    dialer_for: Callable[[Place], Dialer]
    lines: int = 40
    cps: float = 1.0
    plan_every_s: float = 60.0  # case seconds
    horizon_s: float = 4 * 3600.0
    demo_speed: float = 1.0  # clock speed to return to after a real call ends
    step_s: float = 5.0  # the case advances on this fixed grid, whatever the wall clock does
    rng_seed: int = 0  # police randomness is drawn per step from (seed, time): replayable
    idle_stop_s: float = 0.0  # stop after this long with no dashboard watching (0: never)
    truth_xy: Callable[[float], np.ndarray] | None = None  # simulation only
    # Simulated police units (demo only): same model as the evaluation.
    officers: list[Unit] = field(default_factory=list)
    officers_at: float = float("inf")
    officer_cfg: OfficerConfig = field(default_factory=OfficerConfig)
    ipp: tuple[float, float] = (0.0, 0.0)
    person: dict[str, Any] | None = None  # name, spoken description, photo URL
    incoming: dict[str, Any] | None = None  # a shop call ringing in the judge's browser
    pinned: list[int] = field(default_factory=list)  # demo: the judge's shop is called early
    pin_at: float = 0.0  # case time from which pinned places are dialled
    # Demo: the judge's shop and when (case time) and which way the person passed it.
    judge: dict[str, Any] | None = None
    # The real call in progress, for the dashboard: name, live transcript, result.
    live_call: dict[str, Any] | None = None
    calls: dict[int, CallState] = field(default_factory=dict)
    log: list[dict[str, Any]] = field(default_factory=list)
    # Reported sightings: place id -> (time seen, its uncertainty), case seconds.
    sightings: dict[int, tuple[float, float]] = field(default_factory=dict)
    found: dict[str, Any] | None = None
    error: str | None = None
    # A problem the judge should know about, for the dashboard: main, sub, case time t.
    notice: dict[str, Any] | None = None
    _events: list[Event] = field(default_factory=list)
    _subs: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    _next_plan: float = 0.0
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _last_t: float = 0.0
    _sweeps: list[SweepBuffer] = field(default_factory=list)
    _police_noted: bool = False
    # What the maths did, for the dashboard's maths view: one entry per notable update,
    # and the share of the probability that all "not seen" answers / all police
    # searches have moved elsewhere (1 - product of their evidence).
    _maths: list[dict[str, Any]] = field(default_factory=list)
    _kept_by_answers: float = 1.0
    _kept_by_police: float = 1.0
    officer_horizon_s: float = 300.0  # police plans look this far ahead
    _plan_p: float = 0.0  # chance the current police plan spots him within the horizon
    _plan_p_shown: float = -1.0
    _exec: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1))
    _closed: bool = False

    # ------------------------------------------------------------------ inputs
    def schedule(self, ev: Event) -> None:
        heapq.heappush(self._events, ev)

    def on_outcome(self, o: CallOutcome, summary: str = "") -> None:
        st = self.calls.get(o.place_id)
        if st is not None and o.camera_window is None:
            st.status = CallStatus.DONE if o.answered else CallStatus.NO_ANSWER
            st.summary = summary
            st.saw = o.saw
        place = self.case.places[o.place_id]
        # The window the answer is about: around the time seen, or the half hour
        # before the call. Its chance before and after the update is Bayes' rule.
        window: tuple[float, float] | None = None
        if o.answered and o.saw is True and o.t_seen is not None:
            half = max(2.0 * o.t_seen_sigma, 120.0)
            window = (o.t_seen - half, o.t_seen + half)
        elif o.answered and o.saw is False:
            window = (o.t_call - self.case.planner.recall_window_s, o.t_call)
        before = self.passed_chance(place, *window) if window else None
        n0 = len(self.case.trace)
        self.case.apply_outcome(o)
        after = self.passed_chance(place, *window) if window else None
        kept = self._kept_since(n0, "not_seen")
        self._kept_by_answers *= kept
        if o.saw or o.camera_saw:
            self._maths_event("seen", place, None, before=_r(before), after=_r(after))
        elif o.answered and 1.0 - kept >= 0.01:
            self._maths_event("not_seen", place, 1.0 - kept, before=_r(before), after=_r(after))
        if st is not None and st.real and summary:
            self._note("call", summary, place)
        if o.saw and o.t_seen is not None:
            self.sightings[o.place_id] = (o.t_seen, o.t_seen_sigma)
        if o.camera_saw and o.t_seen is not None:
            self.sightings[o.place_id] = (o.t_seen, 60.0)
        if o.saw:
            self._note("sighting", f"{place.name}: possible sighting", place)
        if o.camera_saw:
            self._note("camera", f"{place.name}: camera shows {self._name()}", place)

    def on_callback(
        self,
        place_id: int,
        t_seen: float,
        attrs: dict[str, str | None],
        bearing: float | None,
        photo: bool,
    ) -> None:
        self.case.apply_callback_sighting(place_id, t_seen, attrs, bearing, photo)
        self.sightings[place_id] = (t_seen, 60.0)
        place = self.case.places[place_id]
        self._note("callback", f"{place.name} called back{' with a photo' if photo else ''}", place)
        if self.officers:
            unit = nearest_unit(self.officers, place.xy)
            unit.target = np.asarray(place.xy, dtype=np.float64)
            unit.confirmed = photo

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ loop
    async def submit(self, fn: Callable[..., T], *args: Any) -> T:
        """Run ``fn`` on this search's worker thread. All case mutations go through it,
        so heavy numerics never block the event loop and never race each other."""
        if self._closed:  # the search has ended: nothing else changes it, run inline
            return fn(*args)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._exec, partial(fn, *args))

    async def run(self, tick_s: float = 0.25) -> None:
        # The case moves in fixed steps of ``step_s`` case seconds, so planning, police
        # moves and simulated answers happen at the same case times on every replay.
        # The grid starts where the case starts, never at a clock reading (a startup
        # delay of a few milliseconds would shift every step at high speed).
        t_grid = math.floor(self.case.pf.t / self.step_s) * self.step_s
        self._next_plan = t_grid + 30.0
        self._last_t = t_grid
        last_pub = watched = time.monotonic()
        try:
            while not self._stop.is_set():
                if self._subs or self._call_in_progress():
                    watched = time.monotonic()
                elif self.idle_stop_s and time.monotonic() - watched > self.idle_stop_s:
                    log.info("search %s stopped: nobody watching", self.search_id)
                    break
                target = min(self.clock.now(), self.horizon_s)
                while t_grid + self.step_s <= target + 1e-9 and self.found is None:
                    t_grid += self.step_s
                    for place, t_start in await self.submit(self._tick, t_grid):
                        dialer = self.dialer_for(place)
                        if isinstance(dialer, SimDialer):
                            await self.submit(dialer.dial_sync, self, place, t_start)
                        else:
                            await dialer.dial(self, place, t_start)
                done = t_grid >= self.horizon_s - 1e-9 or self.found is not None
                if done or time.monotonic() - last_pub >= 1.0:
                    self._publish(await self.submit(self.frame))
                    last_pub = time.monotonic()
                if done:
                    break
                await asyncio.sleep(tick_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never die silently: tell the dashboard and the log
            log.exception("search %s crashed", self.search_id)
            self.error = f"{type(e).__name__}: {e}"
            self._publish({"type": "error", "search_id": self.search_id, "error": self.error})
        finally:
            self._closed = True
            self._exec.shutdown(wait=False)
            log.info("search ended %s", json.dumps(self.summary()))

    def summary(self) -> dict[str, Any]:
        """One line per search for the server log, so any run can be looked at later."""
        call = self.live_call or {}
        return {
            "search": self.search_id,
            "seed": self.rng_seed,
            "found_min": round(self.found["t"] / 60, 1) if self.found else None,
            "t_min": round(self.case.pf.t / 60, 1),
            "calls": len(self.calls),
            "sightings": len(self.sightings),
            "judge": self.judge,
            "judge_call": {k: call.get(k) for k in ("name", "saw", "summary")} if call else None,
            "error": self.error,
        }

    def _call_in_progress(self) -> bool:
        return self.incoming is not None or bool(self.live_call and not self.live_call["ended"])

    def _tick(self, t: float) -> list[tuple[Place, float]]:
        """One step on the worker thread: advance, fold in due events, move officers,
        and decide which places to dial (returned; dialing happens on the event loop)."""
        self.case.advance_to(t)
        while self._events and self._events[0].t <= t:
            self._handle(heapq.heappop(self._events))
        if self.truth_xy is not None and self.officers and t >= self.officers_at:
            # Fixed 15 s sub-steps, exactly as in the batch evaluation: a coarse tick
            # would let officers jump past the person between position checks.
            t_sub = max(self._last_t, self.officers_at)
            while t_sub < t and self.found is None:
                dt = min(15.0, t - t_sub)
                t_sub += dt
                if move_officers(
                    self.officers,
                    t_sub,
                    dt,
                    self.officer_cfg,
                    self.truth_xy,
                    self.ipp,
                    np.random.default_rng([self.rng_seed, int(t_sub)]),
                    False,
                    router_for(self.case.graph),
                ):
                    self.found = {
                        "t": round(t_sub),
                        "text": f"Found by officers {int(t_sub // 60)} minutes after "
                        f"{self._name()} went missing.",
                    }
                    self._note("found", self.found["text"], None)
                    break
                if not self._sweeps:
                    self._sweeps = [SweepBuffer() for _ in self.officers]
                for unit, buf in zip(self.officers, self._sweeps, strict=True):
                    buf.add(unit.looks)
        self._last_t = t
        if t < self._next_plan:
            return []
        return self._plan(t)

    def _handle(self, e: Event) -> None:
        if e.kind in ("call_done", "camera") and e.outcome is not None:
            self.on_outcome(e.outcome)
        elif e.kind == "callback" and e.place_id >= 0:
            self.on_callback(e.place_id, e.t_seen, e.attrs, e.bearing, e.photo)

    def _plan(self, t: float) -> list[tuple[Place, float]]:
        active = (CallStatus.DIALING, CallStatus.TALKING)
        busy = {pid for pid, c in self.calls.items() if c.status in active}
        free = self.lines - len(busy)
        k = int(min(free, self.cps * self.plan_every_s))
        reach = self.case.pf.credible_radius(0.95) + 500.0
        to_dial: list[tuple[Place, float]] = []
        planned = self.case.plan(k, busy, max_radius_m=reach)
        first: list[int] = []
        if t >= self.pin_at:
            first = [p for p in self.pinned if p not in self.calls and p not in busy]
            self.pinned = []
        held_back = set(self.pinned)  # pinned for a later wave: not dialled before then
        order = first + [
            c.place_id for c in planned if c.place_id not in first and c.place_id not in held_back
        ]
        chance = {c.place_id: c.p_detect_any for c in planned}
        for i, pid in enumerate(order[: max(k, len(first))]):
            call_place_id = pid
            place = self.case.places[call_place_id]
            t_start = t + i / self.cps
            real = not isinstance(self.dialer_for(place), SimDialer)
            st = CallState(place.place_id, t_start, real=real, p=chance.get(pid))
            self.calls[place.place_id] = st
            to_dial.append((place, t_start))
        if to_dial:
            self._note("wave", f"Calling {len(to_dial)} places", None)
            ps = [self.calls[p.place_id].p for p, _ in to_dial]
            known = [x for x in ps if x is not None]
            dialled = {p.place_id for p, _ in to_dial}
            # Greedy marginal gains add up to the batch's chance of reaching a witness.
            batch = sum(c.gain for c in planned if c.place_id in dialled)
            self._maths_event(
                "wave",
                None,
                None,
                n=len(to_dial),
                p_max=max(known) if known else None,
                p_batch=_r(batch),
            )
        if self.officers and t >= self.officers_at:
            if not self._police_noted:
                self._police_noted = True
                self._note("police", f"{len(self.officers)} police officers start searching", None)
            # Failed searches are evidence.
            n0 = len(self.case.trace)
            for buf in self._sweeps:
                seg = buf.flush()
                if seg is not None:
                    cfg = self.officer_cfg
                    self.case.apply(OfficerSweep(seg, cfg.detect_m, cfg.rate_per_s))
            kept = self._kept_since(n0, "sweep")
            self._kept_by_police *= kept
            if 1.0 - kept >= 0.02:
                self._maths_event("police", None, 1.0 - kept)
            # Then plan each unit's route for the best chance of spotting him over the
            # next few minutes (engine/planner.py), as the batch evaluation does.
            free_units = [u for u in self.officers if not u.confirmed]
            pf = self.case.pf
            cfg = self.officer_cfg
            plan = plan_officers(
                pf.rollout(
                    self.officer_horizon_s,
                    seed=int(np.random.default_rng([self.rng_seed, int(t), 8]).integers(2**63)),
                ),
                pf.weights(),
                [u.xy for u in free_units],
                [(u.xy, u.target) for u in self.officers if u.confirmed],
                cfg.model(),
                pf.dt,
                np.random.default_rng([self.rng_seed, int(t), 7]),
                keep=[u.target for u in free_units],
                router=router_for(self.case.graph),
            )
            for unit, target in zip(free_units, plan.targets, strict=False):
                unit.target = target
            self._plan_p = plan.p_detect
            if abs(plan.p_detect - self._plan_p_shown) >= 0.03:
                self._plan_p_shown = plan.p_detect
                self._maths_event(
                    "plan",
                    None,
                    None,
                    p=_r(plan.p_detect),
                    n=len(free_units),
                    horizon_min=round(self.officer_horizon_s / 60),
                )
        self._next_plan = t + self.plan_every_s
        return to_dial

    # ------------------------------------------------------------------ outputs
    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(q)

    def _publish(self, frame: dict[str, Any]) -> None:
        for q in list(self._subs):
            if q.full():
                q.get_nowait()  # drop the oldest frame for slow clients
            q.put_nowait(frame)

    def _ll(self, xy: tuple[float, float] | np.ndarray) -> list[float]:
        lon, lat = self.to_lonlat.transform(float(xy[0]), float(xy[1]))
        return [round(lat, 6), round(lon, 6)]

    def _kept_since(self, n0: int, kind: str) -> float:
        """Product of the evidence of the ``kind`` updates applied since trace entry
        ``n0``: the probability that stayed (1 minus it moved elsewhere)."""
        return math.prod(float(e["evidence"]) for e in self.case.trace[n0:] if e["kind"] == kind)

    def _maths_event(
        self, kind: str, place: Place | None, moved: float | None, **extra: Any
    ) -> None:
        self._maths.append(
            {
                "t": round(self.case.t),
                "kind": kind,
                "place": place.name if place else None,
                "place_id": place.place_id if place else None,
                "moved": round(moved, 4) if moved is not None else None,
                **extra,
            }
        )
        del self._maths[:-40]

    def _note(self, kind: str, text: str, place: Place | None) -> None:
        self.log.append(
            {
                "t": round(self.case.t),
                "kind": kind,
                "text": text,
                "place": place.name if place else None,
                "place_id": place.place_id if place else None,
                "at": self._ll(place.xy) if place else None,
            }
        )

    def _name(self) -> str:
        return str((self.person or {}).get("name") or "the person")

    def sighting_belief(self, place_id: int) -> float:
        """Posterior probability that the person really passed ``place_id`` around the
        reported time, given every answer so far: the weight of particle paths that came
        within the place's view radius in that window. A false sighting fades as the
        other answers contradict it."""
        t_seen, sigma = self.sightings[place_id]
        half = max(2.0 * sigma, 120.0)
        return self.passed_chance(self.case.places[place_id], t_seen - half, t_seen + half)

    def passed_chance(self, place: Place, t_from: float, t_to: float) -> float:
        """Posterior probability that the person came within view of ``place`` between
        ``t_from`` and ``t_to``: the weight of the particle paths that did."""
        pf = self.case.pf
        a, b = pf.step_of(max(t_from, 0.0)), pf.step_of(min(t_to, pf.t))
        if b < a:
            return 0.0
        seg = pf.hist_xy[a : b + 1]
        d = np.hypot(seg[..., 0] - place.xy[0], seg[..., 1] - place.xy[1]).min(axis=0)
        return float(pf.weights()[d <= max(place.radius_m, 50.0)].sum())

    def _story_log(self) -> list[dict[str, Any]]:
        """Every meaningful event, plus the first wave of calls; the once-a-minute
        "calling N places" notes would otherwise crowd out the story."""
        waves = [e for e in self.log if e["kind"] == "wave"]
        rest = [e for e in self.log if e["kind"] != "wave"]
        return waves[:1] + rest[-200:]

    def _call_frame(self) -> dict[str, Any] | None:
        c = self.live_call
        if c is None:
            return None
        lines = [[who, text] for who, text in list(c["transcript"])]
        return {k: v for k, v in c.items() if k != "transcript"} | {"lines": lines}

    def frame(self, n_heat: int = 1200) -> dict[str, Any]:
        pf = self.case.pf
        w = pf.weights()
        pos = pf.positions()
        rng = np.random.default_rng(int(pf.t))
        idx = rng.choice(pf.n, size=min(n_heat, pf.n), replace=True, p=w)
        lon, lat = self.to_lonlat.transform(pos[idx, 0], pos[idx, 1])
        # Display only: its own random stream, so publishing a frame (once a wall-clock
        # second, more often with more viewers) never changes how the search plays out.
        leads = [
            {"at": self._ll(xy), "p": round(m, 3)}
            for xy, m in pf.top_clusters(2, 150.0, 300.0, rng=np.random.default_rng([int(pf.t), 1]))
        ]
        calls = [
            {
                "id": c.place_id,
                "name": self.case.places[c.place_id].name,
                "at": self._ll(self.case.places[c.place_id].xy),
                "status": c.status.value,
                "real": c.real,
                "saw": c.saw,
                "summary": c.summary,
                "p": round(c.p, 4) if c.p is not None else None,
                "belief": (
                    round(self.sighting_belief(c.place_id), 3)
                    if c.place_id in self.sightings
                    else None
                ),
            }
            for c in self.calls.values()
        ]
        frame: dict[str, Any] = {
            "type": "state",
            "search_id": self.search_id,
            "t": round(pf.t),
            "heat": [[round(a, 6), round(b, 6)] for a, b in zip(lat, lon, strict=True)],
            "leads": leads,
            "calls": calls,
            "log": self._story_log(),
            "r50_m": round(pf.credible_radius(0.5)),
            "found": self.found,
            "person": self.person,
            "incoming": self.incoming,
            "notice": self.notice,
            "last_seen": self._ll(self.ipp),
            "speed": self.clock.speed,
            "call": self._call_frame(),
            "beliefs": {str(pid): round(self.sighting_belief(pid), 3) for pid in self.sightings},
            # when each sighting happened (an answer often comes in long after)
            "seen_at": {str(pid): round(max(t, 0.0)) for pid, (t, _) in self.sightings.items()},
            "maths": {
                "paths": pf.n,
                "moved_by_answers": round(1.0 - self._kept_by_answers, 4),
                "moved_by_police": round(1.0 - self._kept_by_police, 4),
                "events": self._maths[-8:],
                "police_at": self.officers_at if self.officers else None,
            },
        }
        if self.truth_xy is not None:
            frame["truth"] = self._ll(self.truth_xy(pf.t))
        if self.officers and pf.t >= self.officers_at:
            frame["units"] = [self._ll(u.xy) for u in self.officers]
        return frame
