"""Replay the live demo offline to choose a default incident.

Runs the same ``LiveSearch`` code the dashboard uses, on a fast clock, with the judge's
shop answering truthfully (what the call card tells the judge) after a given delay.
Prints when the person is found. Since the live demo is replayable (fixed time grid,
per-call and per-step random streams), the same seed and delay give the same result.

    uv run python scripts/demo_replay.py 63 41 58                      # seeds to try
    uv run python scripts/demo_replay.py --story autism_child 1 2 3   # the child story
"""

from __future__ import annotations

import asyncio
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pyproj import Transformer

from searchlight.engine.case import CallOutcome, CaseSetup, Place, SearchCase
from searchlight.engine.filter import FilterConfig
from searchlight.engine.subjects import SUBJECTS
from searchlight.geo.osm import load_attractors, load_town
from searchlight.live.agent import CallReport
from searchlight.live.bridge import report_to_outcome
from searchlight.live.orchestrator import Clock, Dialer, LiveSearch, SimDialer
from searchlight.live.server import compass, pick_judge_place
from searchlight.sim.officers import Unit
from searchlight.sim.runner import IncidentConfig, make_incident
from searchlight.sim.world import Event, World

TOWN = "data/towns/sf_big"
DELAYS: tuple[float | None, ...] = (45.0, 150.0, None)  # judge answers after (s); None declines


class TruthfulJudge:
    """Answers the pinned shop's call the way the call card tells the judge to."""

    def __init__(self, pass_t: float | None, heading: str | None, delay: float | None) -> None:
        self.pass_t, self.heading, self.delay = pass_t, heading, delay

    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None:
        if self.delay is None:  # declined: counts as not answered, as in the dashboard
            no_answer = CallOutcome(place.place_id, t_case + 20.0, answered=False)
            search.schedule(Event(t_case + 20.0, "call_done", place.place_id, no_answer))
            return
        t_end = t_case + self.delay
        if self.pass_t is not None and self.pass_t <= t_case:
            r = CallReport(
                reached_person=True,
                saw_person="yes",
                minutes_ago=round((t_end - self.pass_t) / 60),
                heading=self.heading,
                summary="judge saw him",
            )
        else:
            r = CallReport(reached_person=True, saw_person="no", summary="judge did not")
        search.schedule(
            Event(t_end, "call_done", place.place_id, report_to_outcome(r, place.place_id, t_end))
        )


def replay(
    seed: int, delay: float | None, story: str = "dementia"
) -> tuple[int, float | None, float | None, str]:
    graph, places, meta = load_town(TOWN)
    attractors = load_attractors(TOWN)
    model = SUBJECTS[story]
    drawn_to = attractors.get(model.attractor or "", ())
    cfg = IncidentConfig.for_subject(story)
    truth, subject, ipp, familiar = make_incident(graph, seed, cfg, attractors)
    t0 = cfg.report_delay_s
    judge, pass_t = pick_judge_place(places, truth, t0, t0 + 90.0)
    heading = compass(truth.heading_at(pass_t)) if pass_t is not None else None
    world = World(
        places,
        truth,
        subject,
        np.random.default_rng(seed * 7919 + 1),
        per_call_seed=seed,
        model=model,
    )
    case = SearchCase(
        graph,
        places,
        CaseSetup(
            ipp,
            model.describe(subject, cfg.clutter_match),
            familiar,
            reported_at_s=t0,
            attractors=drawn_to,
        ),
        seed=seed,
        filter_config=FilterConfig(n_particles=4000, false_alarm_prior=cfg.false_alarm_prior),
        motion=model.motion,
    )
    sim, judge_line = SimDialer(world), TruthfulJudge(pass_t, heading, delay)

    def dialer_for(p: Place) -> Dialer:
        return judge_line if p.place_id == judge else sim

    search = LiveSearch(
        f"replay-{seed}",
        case,
        Clock(t0, speed=900.0),
        Transformer.from_crs(meta.crs, "EPSG:4326", always_xy=True),
        dialer_for,
        rng_seed=seed,
        truth_xy=truth.at,
        officers=[
            Unit(np.asarray(ipp, float), np.asarray(ipp, float)) for _ in range(cfg.n_officers)
        ],
        officers_at=t0 + cfg.officer_delay_s,
        ipp=ipp,
        horizon_s=t0 + 3600.0,
    )
    search.pinned, search.pin_at = [judge], t0 + 60.0
    asyncio.run(search.run(tick_s=0.02))
    found = search.found["t"] / 60 if search.found else None
    ago = (
        f"{(t0 + 90 - pass_t) / 60:.0f} min before the call, heading {heading}"
        if pass_t
        else "never"
    )
    return seed, delay, found, ago


if __name__ == "__main__":
    args = sys.argv[1:]
    story = "dementia"
    if args[:1] == ["--story"]:
        story, args = args[1], args[2:]
    seeds = [int(a) for a in args] or [63]
    jobs = [(s, d, story) for s in seeds for d in DELAYS]
    with ProcessPoolExecutor(3) as ex:
        for seed, delay, found, ago in ex.map(replay, *zip(*jobs, strict=True)):
            when = (
                f"found {found:.0f} min after going missing" if found else "not found within 80 min"
            )
            act = "declined        " if delay is None else f"answer after {delay:4.0f} s"
            print(
                f"seed {seed:3d}  {act}: {when}  (judge's shop passed {ago})",
                flush=True,
            )
