from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from pyproj import Transformer

from searchlight.engine.case import CaseSetup, Place, SearchCase
from searchlight.engine.filter import FilterConfig
from searchlight.engine.matching import Description
from searchlight.geo.graph import StreetGraph
from searchlight.live.orchestrator import Clock, LiveSearch, SimDialer
from searchlight.sim.truth import simulate_truth
from searchlight.sim.world import World


def test_live_search_runs_in_sim_mode_and_publishes_frames() -> None:
    g = StreetGraph.grid(15, 15, 80.0)
    rng = np.random.default_rng(0)
    places = [
        Place(i, f"Shop {i}", "convenience", tuple(g.node_xy[n]), f"+1555{i:07d}", 35.0, 0.9, 0.5)
        for i, n in enumerate(rng.choice(g.n_nodes, 60, replace=False))
    ]
    start = tuple(g.node_xy[g.nearest_node((560.0, 560.0))])
    truth = simulate_truth(g, start, 3 * 3600, rng)
    subject = {"sex": "male", "age_band": "75_plus", "top_color": "blue"}
    world = World(places, truth, subject, np.random.default_rng(1))
    case = SearchCase(
        g,
        places,
        CaseSetup(start, Description(subject), reported_at_s=1200),
        filter_config=FilterConfig(n_particles=1500),
    )
    tr = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    live = LiveSearch(
        "s1",
        case,
        Clock(case_t0=1200.0, speed=600.0),
        tr,
        dialer_for=lambda p: SimDialer(world),
        truth_xy=truth.at,
    )

    async def go() -> list[dict[str, Any]]:
        q = live.subscribe()
        task = asyncio.create_task(live.run(tick_s=0.05))
        frames = [await asyncio.wait_for(q.get(), 30) for _ in range(3)]  # generous: CI load
        live.stop()
        await task
        return frames

    async def after_end() -> dict[str, Any]:
        return await live.submit(live.frame)  # a reconnecting page, or GET /api/searches

    frames = asyncio.run(go())
    last = frames[-1]
    assert last["t"] > 1200 and len(last["heat"]) > 100 and last["leads"]
    assert live.calls, "planner should have dialed some places"
    assert "truth" in last
    # An ended search still answers (it used to raise "cannot schedule new futures").
    assert asyncio.run(after_end())["search_id"] == "s1"
    assert live.summary()["search"] == "s1" and live.summary()["calls"] == len(live.calls)


def test_sighting_belief_follows_the_evidence() -> None:
    """Belief in a reported sighting is the posterior weight of paths through that place
    around that time: high where he could have been, near zero where he could not."""
    g = StreetGraph.grid(15, 15, 80.0)
    start = tuple(g.node_xy[g.nearest_node((560.0, 560.0))])
    near = tuple(g.node_xy[g.nearest_node((600.0, 560.0))])
    far = tuple(g.node_xy[g.nearest_node((0.0, 0.0))])
    places = [
        Place(0, "Near", "cafe", near, "+15550000000", 35.0, 0.9, 0.5),
        Place(1, "Far", "cafe", far, "+15550000001", 35.0, 0.9, 0.5),
    ]
    case = SearchCase(
        g,
        places,
        CaseSetup(start, Description({"sex": "male"}), reported_at_s=600),
        filter_config=FilterConfig(n_particles=1500),
    )
    case.advance_to(600.0)
    tr = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    live = LiveSearch("s2", case, Clock(case_t0=600.0), tr, dialer_for=lambda p: SimDialer(None))  # type: ignore[arg-type]
    live.sightings = {0: (60.0, 60.0), 1: (60.0, 60.0)}
    near_b, far_b = live.sighting_belief(0), live.sighting_belief(1)
    assert near_b > 0.3, near_b  # 40 m from the last-seen point, a minute later
    assert far_b < 0.01, far_b  # 790 m away after one minute: impossible on foot
    frame = live.frame(n_heat=50)
    assert frame["beliefs"] == {"0": round(near_b, 3), "1": round(far_b, 3)}


def test_per_call_world_answers_do_not_depend_on_call_order() -> None:
    """The live demo replays the same way: each simulated shop's answer comes from its
    own random stream (incident, shop, attempt), not from a shared one."""
    g = StreetGraph.grid(15, 15, 80.0)
    rng = np.random.default_rng(3)
    places = [
        Place(i, f"Shop {i}", "convenience", tuple(g.node_xy[n]), f"+1555{i:07d}", 35.0, 0.9, 0.5)
        for i, n in enumerate(rng.choice(g.n_nodes, 30, replace=False))
    ]
    truth = simulate_truth(g, tuple(g.node_xy[g.nearest_node((560.0, 560.0))]), 3600, rng)
    subject = {"sex": "male", "age_band": "75_plus", "top_color": "blue"}

    def answers(order: list[int]) -> dict[int, tuple[Any, ...]]:
        world = World(places, truth, subject, np.random.default_rng(1), per_call_seed=37)
        out = {}
        for pid in order:
            evs = world.call(pid, 1800.0)
            o = evs[0].outcome
            out[pid] = (len(evs), o.answered, o.saw, o.t_seen) if o else (len(evs),)
        return out

    ids = [p.place_id for p in places]
    assert answers(ids) == answers(ids[::-1])
