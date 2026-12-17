"""Simulated witnesses: what really happens when a place is called.

Every place has hidden traits (does it answer, does it have a camera, how attentive is
the staff, how prone to false sightings, will they actually call back). The engine
never sees these; it only sees the structured outcome of each call, as the call agent
would extract it. Detection probabilities are the engine's assumed models scaled by a
per-place factor, so the engine is always somewhat wrong about witnesses, as in reality.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from searchlight.engine.case import CallOutcome, Place
from searchlight.engine.observations import DEFAULT_DETECTION, ObsKind
from searchlight.engine.subjects import DEMENTIA, SubjectModel
from searchlight.sim.truth import Trajectory

RECALL_WINDOW_S = 1800.0
WATCH_WINDOW_S = 1800.0


@dataclass(frozen=True, slots=True)
class Witness:
    p_answer: float
    has_camera: bool
    willing_camera: float
    willing_look: float
    willing_watch: float
    callback_prob: float
    pod_scale: float
    false_alarm: float
    has_ivr: bool


@dataclass(order=True, slots=True)
class Event:
    t: float
    kind: str = field(compare=False)  # "call_done" | "camera" | "callback"
    place_id: int = field(compare=False)
    outcome: CallOutcome | None = field(default=None, compare=False)
    attrs: dict[str, str | None] = field(default_factory=dict, compare=False)
    bearing: float | None = field(default=None, compare=False)
    photo: bool = field(default=False, compare=False)
    t_seen: float = field(default=0.0, compare=False)


class World:
    def __init__(
        self,
        places: list[Place],
        truth: Trajectory,
        subject_attrs: dict[str, str],
        rng: np.random.Generator,
        per_call_seed: int | None = None,
        model: SubjectModel = DEMENTIA,
    ) -> None:
        self.places = {p.place_id: p for p in places}
        self.model = model
        self.per_call_seed = per_call_seed
        self._attempts: dict[int, int] = {}
        self.truth = truth
        self.subject = subject_attrs
        self.rng = rng
        self.witness = {p.place_id: self._sample_witness(p) for p in places}
        self.calls_placed = 0
        self.minutes_billed = 0.0
        self.true_reports = 0
        self.false_reports = 0
        self.report_truth: dict[int, bool] = {}  # place -> was its last sighting real

    def _sample_witness(self, p: Place) -> Witness:
        r = self.rng
        chain = p.category in {"supermarket", "pharmacy", "bank", "clinic", "post_office"}
        return Witness(
            p_answer=float(np.clip(p.p_answer * r.uniform(0.7, 1.2), 0.05, 0.97)),
            has_camera=bool(r.random() < p.p_camera),
            willing_camera=float(r.uniform(0.3, 0.8)),
            willing_look=float(r.uniform(0.3, 0.8)),
            willing_watch=float(r.uniform(0.5, 0.9)),
            callback_prob=float(r.uniform(0.5, 0.9)),
            pod_scale=float(r.uniform(0.6, 1.3)),
            false_alarm=float(r.uniform(0.01, 0.06)),
            has_ivr=bool(r.random() < (0.7 if chain else 0.1)),
        )

    def _pod(self, kind: ObsKind, tiv: float, w: Witness) -> float:
        d = DEFAULT_DETECTION[kind]
        return float(min(d.pod_max * w.pod_scale, 0.98) * (1 - np.exp(-tiv / d.tau_s)))

    # ------------------------------------------------------------------ outbound call
    def call(self, place_id: int, t: float) -> list[Event]:
        """Place a call at time ``t``. Returns future events (completion, camera result,
        watcher callbacks).

        With ``per_call_seed`` set, each call draws from its own generator (incident,
        place, attempt), so an answer does not depend on the order calls happen in: the
        live demo replays the same way every time. The evaluation keeps one shared
        stream, as it was run."""
        if self.per_call_seed is None:
            return self._call(place_id, t)
        k = self._attempts[place_id] = self._attempts.get(place_id, 0) + 1
        shared, self.rng = self.rng, np.random.default_rng([self.per_call_seed, place_id, k])
        try:
            return self._call(place_id, t)
        finally:
            self.rng = shared

    def _call(self, place_id: int, t: float) -> list[Event]:
        p, w, r = self.places[place_id], self.witness[place_id], self.rng
        self.calls_placed += 1
        ivr = r.uniform(15, 35) if w.has_ivr else 0.0
        if r.random() >= w.p_answer:
            dur = 25.0 + ivr
            self.minutes_billed += dur / 60
            return [Event(t + dur, "call_done", place_id, CallOutcome(place_id, t, answered=False))]

        dur = ivr + r.uniform(45, 120)
        self.minutes_billed += dur / 60
        t_end = t + dur
        o = CallOutcome(place_id, t_end, answered=True)
        events: list[Event] = []

        tiv = self.truth.time_in_view(p.xy, p.radius_m, t - RECALL_WINDOW_S, t)
        if tiv > 0 and r.random() < self._pod(ObsKind.RECALL, tiv, w):
            tc = self.truth.closest_time(p.xy, p.radius_m, t - RECALL_WINDOW_S, t) or t
            o.saw = True
            o.t_seen = float(min(tc + r.normal(0, 180), t))
            o.t_seen_sigma = 240.0
            o.bearing = self._noisy_bearing(tc)
            o.reported_attrs = self._report_attrs(true_subject=True)
            self.true_reports += 1
            self.report_truth[place_id] = True
        elif r.random() < w.false_alarm:
            self.false_reports += 1
            self.report_truth[place_id] = False
            o.saw = True
            o.t_seen = float(t - r.uniform(0, RECALL_WINDOW_S))
            o.t_seen_sigma = 240.0
            o.bearing = float(r.uniform(-np.pi, np.pi)) if r.random() < 0.5 else None
            o.reported_attrs = self._report_attrs(true_subject=False)
        else:
            o.saw = False
            if r.random() < w.willing_look:
                now_tiv = self.truth.time_in_view(p.xy, p.radius_m, t - 60, t + 60)
                if now_tiv > 0 and r.random() < self._pod(ObsKind.LOOK_NOW, now_tiv, w):
                    o.saw = True
                    o.t_seen = t
                    o.t_seen_sigma = 60.0
                    o.bearing = self._noisy_bearing(t)
                    o.reported_attrs = self._report_attrs(true_subject=True)
                    self.true_reports += 1
                    self.report_truth[place_id] = True
                else:
                    o.looked_now = True

        if w.has_camera and r.random() < w.willing_camera:
            events.append(self._camera_result(place_id, t, t_end))
        if r.random() < w.willing_watch:
            o.watch_until = t_end + WATCH_WINDOW_S
            events += self._watch(place_id, t_end, t_end + WATCH_WINDOW_S)
        events.append(Event(t_end, "call_done", place_id, o))
        return events

    def _camera_result(self, place_id: int, t_call: float, t_end: float) -> Event:
        p, w, r = self.places[place_id], self.witness[place_id], self.rng
        radius = p.radius_m * 0.7  # camera covers the frontage, not the whole block
        tiv = self.truth.time_in_view(p.xy, radius, 0.0, t_call)
        o = CallOutcome(place_id, t_call, answered=True, camera_window=(0.0, t_call))
        if tiv > 0 and r.random() < self._pod(ObsKind.CAMERA, tiv, w):
            o.camera_saw = True
            tc = self.truth.closest_time(p.xy, radius, 0.0, t_call) or t_call
            o.t_seen = float(tc + r.normal(0, 30))
            o.reported_attrs = {k: v for k, v in self.subject.items() if k != "appears_lost"}
        else:
            o.camera_saw = False
        return Event(t_end + r.uniform(240, 720), "camera", place_id, o)

    def _watch(self, place_id: int, a: float, b: float) -> list[Event]:
        p, w, r = self.places[place_id], self.witness[place_id], self.rng
        tc = self.truth.closest_time(p.xy, p.radius_m, a, b)
        if tc is None:
            return []
        tiv = self.truth.time_in_view(p.xy, p.radius_m, a, b)
        if r.random() >= self._pod(ObsKind.WATCH, tiv, w) or r.random() >= w.callback_prob:
            return []
        return [
            Event(
                tc + r.uniform(30, 180),
                "callback",
                place_id,
                attrs=self._report_attrs(true_subject=True),
                bearing=self._noisy_bearing(tc),
                photo=bool(r.random() < 0.4),
                t_seen=tc,
            )
        ]

    # ------------------------------------------------------------------ broadcast
    def broadcast_watchers(
        self,
        points: list[tuple[float, float]],
        radius: float,
        p_answer: float,
        t0: float,
        duration: float,
        pod_scale: float,
        callback_prob: float,
    ) -> list[Event]:
        """One-way recorded alert (the existing method): listeners become passive
        watchers; anyone who notices the person may phone the police."""
        out: list[Event] = []
        r = self.rng
        for xy in points:
            if r.random() >= p_answer:
                continue
            tc = self.truth.closest_time(xy, radius, t0, t0 + duration)
            if tc is None:
                continue
            tiv = self.truth.time_in_view(xy, radius, t0, t0 + duration)
            d = DEFAULT_DETECTION[ObsKind.WATCH]
            pod = min(d.pod_max * pod_scale, 0.98) * (1 - np.exp(-tiv / d.tau_s))
            if r.random() < pod and r.random() < callback_prob:
                out.append(
                    Event(
                        tc + r.uniform(60, 240),
                        "callback",
                        -1,
                        t_seen=tc,
                        attrs={"_xy": f"{xy[0]},{xy[1]}"},
                    )
                )
        return out

    # ------------------------------------------------------------------ helpers
    def _noisy_bearing(self, t: float) -> float | None:
        if self.rng.random() < 0.4:
            return None
        return float(self.truth.heading_at(t) + self.rng.normal(0, 0.5))

    def _report_attrs(self, true_subject: bool) -> dict[str, str | None]:
        r, m = self.rng, self.model
        out: dict[str, str | None] = {}
        for attr, table in m.base_rates.items():
            if r.random() > 0.7:
                continue  # not mentioned
            values = list(table)
            if true_subject:
                truth = self.subject.get(attr)
                if attr == "appears_lost":
                    out[attr] = "yes" if r.random() < m.accuracy[attr] else "no"
                elif truth is not None and r.random() < m.accuracy[attr]:
                    out[attr] = truth
                else:
                    out[attr] = str(r.choice(values))
            else:
                # Someone else who looked similar enough to report: the same age group
                # (older, or a child), same sex more often than not, clothing from base
                # rates.
                if attr == "age_band":
                    out[attr] = str(r.choice(list(m.lookalike_ages)))
                elif attr == "sex":
                    out[attr] = (
                        self.subject.get("sex") if r.random() < 0.7 else str(r.choice(values))
                    )
                elif attr == "appears_lost":
                    out[attr] = "yes" if r.random() < 0.3 else "no"
                else:
                    probs = np.array(list(table.values()))
                    out[attr] = str(r.choice(values, p=probs / probs.sum()))
        return out
