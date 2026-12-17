from __future__ import annotations

import numpy as np
import pytest

from searchlight.engine.exposure import exposure
from searchlight.engine.filter import FilterConfig, TrajectoryParticleFilter
from searchlight.engine.matching import Description
from searchlight.engine.motion import MotionModel, MotionParams
from searchlight.engine.observations import DEFAULT_DETECTION, NotSeen, ObsKind, Seen
from searchlight.engine.planner import Candidate, Planner
from searchlight.geo.graph import StreetGraph


@pytest.fixture(scope="module")
def grid() -> StreetGraph:
    return StreetGraph.grid(21, 21, spacing_m=80.0)  # 1.6 km x 1.6 km


def make_filter(
    grid: StreetGraph, seed: int = 0, n: int = 3000, **mp: float
) -> TrajectoryParticleFilter:
    motion = MotionModel(grid, MotionParams(**mp))
    centre = tuple(grid.node_xy[grid.nearest_node((800.0, 800.0))])
    return TrajectoryParticleFilter(
        motion, centre, np.random.default_rng(seed), FilterConfig(n_particles=n, dt_s=15.0)
    )


# ---------------------------------------------------------------- graph
def test_grid_structure(grid: StreetGraph) -> None:
    assert grid.n_nodes == 21 * 21
    assert grid.n_edges == 2 * (2 * 21 * 20)
    assert np.all(grid.edge_len > 0)
    rev = grid.edge_rev
    assert np.all(rev >= 0)
    assert np.all(grid.edge_u[rev] == grid.edge_v)
    assert np.all(rev[rev] == np.arange(grid.n_edges))
    for node in (0, 220, 440):
        outs = grid.out_edges_of(node)
        assert np.all(grid.edge_u[outs] == node)


def test_nearest_edge_projects(grid: StreetGraph) -> None:
    e, off = grid.nearest_edge((85.0, 3.0))
    pt = grid.edge_point(np.array([e]), np.array([off]))[0]
    assert np.hypot(*(pt - (85.0, 0.0))) < 1e-6


# ---------------------------------------------------------------- motion
def test_particles_stay_on_graph_and_move_at_speed(grid: StreetGraph) -> None:
    pf = make_filter(grid, rest_rate_per_min=0.0, settle_rate_per_min=0.0, speed_log_sigma=0.0)
    pf.advance_to(600.0)
    s = pf.state
    assert np.all((s.offset >= 0) & (s.offset <= grid.edge_len[s.edge] + 1e-9))
    # Path length walked == speed * time; displacement can't exceed it.
    disp = np.hypot(*(pf.positions() - pf.hist_xy[0].astype(float)).T)
    assert disp.max() <= 0.85 * 600.0 + 1e-6


def test_straightness_increases_displacement(grid: StreetGraph) -> None:
    disp = {}
    for kappa in (0.0, 4.0):
        pf = make_filter(
            grid,
            rest_rate_per_min=0.0,
            settle_rate_per_min=0.0,
            turn_kappa=kappa,
            uturn_penalty=0,
            directed_fraction=0.0,  # isolate the turn model from destination-seeking
        )
        pf.advance_to(900.0)
        disp[kappa] = np.median(np.hypot(*(pf.positions() - pf.hist_xy[0].astype(float)).T))
    assert disp[4.0] > 1.5 * disp[0.0]


def test_per_person_turning_habit_sets_how_far_each_walks(grid: StreetGraph) -> None:
    pf = make_filter(
        grid,
        rest_rate_per_min=0.0,
        settle_rate_per_min=0.0,
        speed_log_sigma=0.0,
        uturn_penalty=0,
        directed_fraction=0.0,
        turn_kappa_log_sigma=1.0,
    )
    k = pf.state.kappa.copy()
    assert k.std() > 0.5  # each particle has its own habit
    pf.advance_to(900.0)
    disp = np.hypot(*(pf.positions() - pf.hist_xy[0].astype(float)).T)
    lo, hi = np.quantile(k, [1 / 3, 2 / 3])
    assert np.median(disp[k >= hi]) > 1.3 * np.median(disp[k <= lo])


def test_per_person_rest_length_keeps_long_resters_close(grid: StreetGraph) -> None:
    pf = make_filter(
        grid,
        rest_rate_per_min=0.5,
        settle_rate_per_min=0.0,
        speed_log_sigma=0.0,
        directed_fraction=1.0,
        rest_mean_log_sigma=1.0,
    )
    r = pf.state.rest_mean.copy()
    pf.advance_to(1200.0)
    disp = np.hypot(*(pf.positions() - pf.hist_xy[0].astype(float)).T)
    lo, hi = np.quantile(r, [1 / 3, 2 / 3])
    assert np.median(disp[r <= lo]) > 1.3 * np.median(disp[r >= hi])


def test_goal_directed_particles_reach_goal(grid: StreetGraph) -> None:
    goal = grid.nearest_node((1600.0, 1600.0))
    motion = MotionModel(
        grid,
        MotionParams(goal_fraction=1.0, goal_beta=6.0, rest_rate_per_min=0, settle_rate_per_min=0),
    )
    pf = TrajectoryParticleFilter(
        motion, (800.0, 800.0), np.random.default_rng(1), FilterConfig(n_particles=500), [goal]
    )
    pf.advance_to(3600.0)
    d = np.hypot(*(pf.positions() - grid.node_xy[goal]).T)
    assert np.mean(d < 100) > 0.8


# ---------------------------------------------------------------- exposure
def test_exposure_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    traj = rng.uniform(0, 500, size=(40, 300, 2)).astype(np.float32)
    places = rng.uniform(0, 500, size=(25, 2))
    radius = rng.uniform(10, 60, size=25)
    fast = exposure(traj, places, radius, dt=15.0)
    d = np.linalg.norm(traj[None].astype(float) - places[:, None, None, :], axis=-1)
    brute = ((d <= radius[:, None, None]).sum(axis=1) * 15.0).astype(np.float32)
    np.testing.assert_allclose(fast, brute)


def test_exposure_at_a_few_places_is_identical_to_the_spatial_hash() -> None:
    # One place per report takes the box-prefilter path; many places take the hash.
    # On real UTM coordinates (float32 histories) both must give the same bits.
    rng = np.random.default_rng(4)
    base = np.array([551000.0, 4180000.0])
    far = np.array([[9e6 + 1e3 * i, 9e6] for i in range(9)])  # forces the hash path
    for spread in (20.0, 200.0, 2000.0):
        traj = (base + rng.normal(0, spread, size=(60, 400, 2))).astype(np.float32)
        places = base + rng.normal(0, 200, size=(3, 2))
        radius = rng.uniform(5, 120, size=3)
        few = exposure(traj, places, radius, dt=15.0)
        many = exposure(traj, np.vstack([places, far]), np.r_[radius, np.ones(9)], dt=15.0)
        assert np.array_equal(few, many[:3])


# ---------------------------------------------------------------- filter + observations
def test_not_seen_never_raises_any_weight_and_lowers_local_mass(grid: StreetGraph) -> None:
    pf = make_filter(grid)
    pf.advance_to(900.0)
    target = tuple(pf.positions()[np.argmax(pf.weights())])
    before = pf.mass_within(target, 60.0)
    obs = NotSeen(0, target, 40.0, 0.0, 900.0, ObsKind.CAMERA, DEFAULT_DETECTION[ObsKind.CAMERA])
    lik = obs.likelihood(pf)
    assert np.all(lik <= 1.0) and np.all(lik > 0)
    pf.update(lik)
    assert pf.mass_within(target, 60.0) < before


def test_seen_raises_local_mass_but_keeps_everyone_alive(grid: StreetGraph) -> None:
    pf = make_filter(grid)
    pf.advance_to(1200.0)
    spot = tuple(pf.hist_xy[pf.step_of(900.0), 0].astype(float))
    before = pf.mass_within(tuple(pf.positions()[0]), 150.0)
    obs = Seen(1, spot, 40.0, 900.0, 120.0, ObsKind.RECALL, DEFAULT_DETECTION[ObsKind.RECALL], 30.0)
    lik = obs.likelihood(pf)
    assert np.all(lik >= 1.0)  # a sighting can never rule anyone out
    pf.update(lik)
    assert pf.mass_within(tuple(pf.positions()[0]), 150.0) >= before


def test_camera_negative_about_the_past_moves_the_present(grid: StreetGraph) -> None:
    """Evidence about 0-10 min ago must change where we think he is at 20 min."""
    pf = make_filter(grid, seed=7)
    pf.advance_to(1200.0)
    east = pf.hist_xy[pf.step_of(300.0), :, 0] > 800.0 + 40  # went east early on
    mass_east_before = pf.weights()[east].sum()
    # A camera 120 m east of the start saw nobody in the first 10 minutes.
    for x in (880.0, 960.0, 1040.0):
        pf.update(
            NotSeen(
                0, (x, 800.0), 30.0, 0, 600, ObsKind.CAMERA, DEFAULT_DETECTION[ObsKind.CAMERA]
            ).likelihood(pf)
        )
    east_now = pf.hist_xy[pf.step_of(300.0), :, 0] > 800.0 + 40
    assert pf.weights()[east_now].sum() < 0.8 * mass_east_before


def test_direction_factor_prefers_matching_heading(grid: StreetGraph) -> None:
    pf = make_filter(grid, seed=2)
    pf.advance_to(600.0)
    north = Seen(
        0,
        (800.0, 900.0),
        60.0,
        300.0,
        60.0,
        ObsKind.RECALL,
        DEFAULT_DETECTION[ObsKind.RECALL],
        30.0,
        bearing=np.pi / 2,
        bearing_kappa=4.0,
    )
    lik = north.likelihood(pf)
    heading = pf.heading_at(300.0)
    going_north = np.abs(np.angle(np.exp(1j * (heading - np.pi / 2)))) < 0.3
    going_south = np.abs(np.angle(np.exp(1j * (heading + np.pi / 2)))) < 0.3
    near = pf.past_exposure(np.array([[800.0, 900.0]]), 60.0, 180, 420)[0] > 0
    assert lik[near & going_north].mean() > lik[near & going_south].mean()


def test_resampling_preserves_posterior_mean(grid: StreetGraph) -> None:
    pf = make_filter(grid, seed=5, n=6000)
    pf.advance_to(600.0)
    pf.logw = np.log(np.random.default_rng(0).uniform(0.01, 1.0, pf.n))
    m0 = pf.mean()
    pf.resample()
    assert np.hypot(*(pf.mean() - m0)) < 25.0


# ---------------------------------------------------------------- planner
def test_planner_prefers_places_inside_the_cloud_and_discounts(grid: StreetGraph) -> None:
    pf = make_filter(grid, seed=4)
    pf.advance_to(900.0)
    near = [Candidate(i, (800.0 + dx, 800.0), 40.0, 0.8, 0.5) for i, dx in enumerate((0, 80, 160))]
    far = [Candidate(10, (0.0, 0.0), 40.0, 0.8, 0.5)]
    plan = Planner().plan(pf, near + far, k=4)
    assert plan[0].place_id in {0, 1, 2}
    gains = [c.gain for c in plan]
    assert gains == sorted(gains, reverse=True)
    busy = Planner().plan(pf, near + far, k=1, in_flight=[plan[0].place_id])
    assert busy[0].place_id != plan[0].place_id


# ---------------------------------------------------------------- matching
def test_feature_lr_direction() -> None:
    harold = Description({"sex": "male", "age_band": "75_plus", "top_color": "blue"})
    good = harold.feature_lr({"sex": "male", "age_band": "75_plus", "top_color": "blue"})
    bad = harold.feature_lr({"sex": "female", "age_band": "under_30", "top_color": "red"})
    assert good > 50 and bad < 0.05
    assert harold.feature_lr({}) == 1.0


# ---------------------------------------------------------------- resample-move
def _posterior_east_mass(pf: TrajectoryParticleFilter, t: float) -> float:
    x = pf.hist_xy[pf.step_of(t), :, 0].astype(float)
    return float(pf.weights()[x > 900.0].sum())


def test_resample_move_is_unbiased_against_large_importance_sampler(grid: StreetGraph) -> None:
    """Posterior from a small filter that resamples + rejuvenates after every report must
    match a 40x larger pure importance sampler (no resampling, exact weights)."""
    from searchlight.engine.case import CaseSetup, Place, SearchCase
    from searchlight.engine.matching import Description

    places = [
        Place(0, "A", "cafe", (960.0, 800.0), "+1", 40.0, 1.0, 0.0),
        Place(1, "B", "cafe", (800.0, 960.0), "+1", 40.0, 1.0, 0.0),
    ]
    setup = CaseSetup((800.0, 800.0), Description({}), reported_at_s=600.0)

    def run(n: int, ess: float, seed: int) -> float:
        case = SearchCase(
            grid,
            places,
            setup,
            seed=seed,
            filter_config=FilterConfig(n_particles=n, resample_ess_frac=ess),
        )
        case.advance_to(900.0)
        case.apply(
            Seen(
                0,
                places[0].xy,
                40.0,
                300.0,
                120.0,
                ObsKind.RECALL,
                DEFAULT_DETECTION[ObsKind.RECALL],
                30.0,
            )
        )
        case.apply(
            NotSeen(
                1, places[1].xy, 40.0, 0.0, 900.0, ObsKind.CAMERA, DEFAULT_DETECTION[ObsKind.CAMERA]
            )
        )
        case.advance_to(1200.0)
        return _posterior_east_mass(case.pf, 1200.0)

    exact = run(120_000, 0.0, seed=1)  # never resamples: plain importance sampling
    small = [run(3000, 1.01, seed=s) for s in range(4)]  # always resample + move
    assert abs(float(np.mean(small)) - exact) < 0.05, (exact, small)


def test_rejuvenation_restores_path_diversity(grid: StreetGraph) -> None:
    from searchlight.engine.case import CaseSetup, Place, SearchCase
    from searchlight.engine.matching import Description

    place = Place(0, "A", "cafe", (960.0, 800.0), "+1", 40.0, 1.0, 0.0)
    setup = CaseSetup((800.0, 800.0), Description({}), reported_at_s=600.0)

    def unique_paths(rejuvenate: bool) -> int:
        case = SearchCase(
            grid,
            [place],
            setup,
            seed=3,
            filter_config=FilterConfig(
                n_particles=2000, resample_ess_frac=1.01, rejuvenate=rejuvenate
            ),
        )
        case.advance_to(1500.0)
        for _ in range(4):
            case.apply(
                Seen(
                    0,
                    place.xy,
                    40.0,
                    300.0,
                    120.0,
                    ObsKind.RECALL,
                    DEFAULT_DETECTION[ObsKind.RECALL],
                    30.0,
                )
            )
        k = case.pf.step_of(1200.0)
        return len(np.unique(case.pf.hist_xy[k].round(1), axis=0))

    assert unique_paths(True) > 3 * unique_paths(False)


def test_officer_sweep_is_time_synchronous(grid: StreetGraph) -> None:
    """A sweep only rules out trajectories that were near the officer at the same time."""
    from searchlight.engine.observations import OfficerSweep

    pf = make_filter(grid, seed=6)
    pf.advance_to(900.0)
    k = pf.step_of(600.0)
    spot = tuple(pf.hist_xy[k, 0].astype(float))
    rate = float(np.log(2.0) / 2.5)  # one 2.5 s look in view misses half the time
    sweep = OfficerSweep(((k * pf.dt, *spot, 2.5),), radius_m=40.0, rate_per_s=rate)
    lik = sweep.likelihood(pf)
    near_then = np.hypot(*(pf.hist_xy[k].astype(float) - spot).T) <= 40.0
    assert np.allclose(lik[near_then], 0.5) and np.allclose(lik[~near_then], 1.0)
    # Same place one step later (person may have been there earlier or later): only
    # trajectories near the spot at THAT step are affected.
    later = OfficerSweep((((k + 1) * pf.dt, *spot, 2.5),), 40.0, rate).likelihood(pf)
    near_later = np.hypot(*(pf.hist_xy[k + 1].astype(float) - spot).T) <= 40.0
    assert np.array_equal(later < 1.0, near_later)


def test_police_routes_follow_the_streets(grid: StreetGraph) -> None:
    """A unit crossing town drives along streets, never through a block."""
    from searchlight.geo.route import StreetRouter, along, length

    router = StreetRouter(grid)
    line = router.route(np.array([0.0, 0.0]), np.array([400.0, 240.0]))
    assert abs(length(line) - 640.0) < 1e-6  # the Manhattan distance
    pts = along(line, np.linspace(0.0, 640.0, 200))
    on_a_street = (np.abs(pts[:, 0] / 80.0 - np.round(pts[:, 0] / 80.0)) < 1e-9) | (
        np.abs(pts[:, 1] / 80.0 - np.round(pts[:, 1] / 80.0)) < 1e-9
    )
    assert on_a_street.all()


def test_a_close_pass_usually_spots_the_person(grid: StreetGraph) -> None:
    """Driving straight past someone standing on the street finds them about 80% of the
    time (the sweep width in sim/officers.py); one street over, never."""
    from searchlight.geo.route import StreetRouter
    from searchlight.sim.officers import OfficerConfig, Unit, move_officers

    router, cfg = StreetRouter(grid), OfficerConfig()

    def found(person: tuple[float, float], seed: int) -> bool:
        unit = Unit(np.array([0.0, 800.0]), np.array([1600.0, 800.0]))
        rng = np.random.default_rng(seed)
        here = np.array(person)
        for t in np.arange(15.0, 240.0, 15.0):  # long enough to drive past
            if move_officers([unit], t, 15.0, cfg, lambda _: here, (0.0, 0.0), rng, False, router):
                return True
        return False

    rate = np.mean([found((800.0, 800.0), s) for s in range(400)])
    assert 0.72 < rate < 0.88
    assert not any(found((800.0, 880.0), s) for s in range(50))


def test_thompson_targets_follow_belief_and_spread_out() -> None:
    from searchlight.sim.officers import thompson_targets

    rng = np.random.default_rng(0)
    pos = np.vstack([rng.normal((0, 0), 30, (900, 2)), rng.normal((2000, 0), 30, (100, 2))])
    w = np.full(1000, 1 / 1000)
    first = [thompson_targets(pos, w, 1, rng)[0][0] < 1000 for _ in range(400)]
    assert 0.85 < np.mean(first) < 0.95  # probability matching: ~90% to the 90% cluster
    two = thompson_targets(pos, w, 2, rng, min_sep_m=300.0)
    assert abs(two[0][0] - two[1][0]) > 1000  # the second unit covers the other cluster


def test_fictional_names_are_unique_and_reproducible() -> None:
    from searchlight.geo.osm import fictional_names, town_seed

    cats = ["other_shop"] * 972 + ["restaurant"] * 770 + ["library"] * 30 + ["cafe"] * 344
    names = fictional_names(cats, town_seed("sf_big"))
    assert len(set(names)) == len(names)
    assert names == fictional_names(cats, town_seed("sf_big"))
    assert names[972].endswith("'s Kitchen")  # natural forms first
    assert not any("'s" in n for n in names[1742:1772])  # no "Alvarez's Branch Library"


def test_attractors_draw_particles_and_leave_dementia_unchanged() -> None:
    from searchlight.engine.motion import AUTISM_CHILD

    g = StreetGraph.grid(15, 15, 80.0)
    start = tuple(g.node_xy[g.nearest_node((560.0, 560.0))])
    water = ((int(g.nearest_node((1100.0, 1100.0))),),)

    def rng() -> np.random.Generator:
        return np.random.default_rng(5)

    plain = MotionModel(g, MotionParams()).init_particles(start, 500, rng())
    with_water = MotionModel(g, MotionParams(), water).init_particles(start, 500, rng())
    assert np.array_equal(plain.goal_node, with_water.goal_node)  # share 0: same draws
    child = MotionModel(g, AUTISM_CHILD, water).init_particles(start, 4000, rng())
    share = np.mean(child.goal_node == water[0][0])
    assert 0.40 < share < 0.50  # half are goal-directed, 90% of those head for water


# ---------------------------------------------------------------- mistaken sightings
def test_lookalike_report_is_weak_evidence_but_a_mismatch_still_counts() -> None:
    """A mistaken report comes from someone who resembled the description, so matching
    it on sex and age says little; contradicting it still says a lot."""
    attrs = {"sex": "male", "age_band": "75_plus", "top_color": "blue"}
    naive, lookalike = Description(attrs), Description(attrs, clutter_match=0.5)
    match: dict[str, str | None] = {"sex": "male", "age_band": "75_plus"}
    assert naive.feature_lr(match) > 15  # street base rates: looks like strong evidence
    assert 1.0 < lookalike.feature_lr(match) < naive.feature_lr(match) / 5
    assert lookalike.feature_lr({"sex": "female"}) < 0.2


def test_learned_false_alarm_rate_follows_the_answers(grid: StreetGraph) -> None:
    """Sightings scattered where no single walk could have been raise the learned rate
    of mistaken reports; a run of plain "no"s lowers it. A "no" far from every walk
    moves no probability, with or without the learned rate."""
    from searchlight.engine.case import CaseSetup, Place, SearchCase

    rng = np.random.default_rng(5)
    nodes = rng.choice(grid.n_nodes, 48, replace=False)
    places = [
        Place(i, f"P{i}", "cafe", tuple(grid.node_xy[n]), "+1", 40.0, 1.0, 0.0)
        for i, n in enumerate(nodes)
    ]

    def case() -> SearchCase:
        c = SearchCase(
            grid,
            places,
            CaseSetup((800.0, 800.0), Description({}), reported_at_s=600.0),
            seed=1,
            filter_config=FilterConfig(n_particles=2000, false_alarm_prior=(0.05, 1.0)),
        )
        c.advance_to(900.0)
        return c

    def learned(c: SearchCase) -> float:
        assert c.pf.false_alarm is not None
        return float(c.pf.weights() @ c.pf.false_alarm)

    det = DEFAULT_DETECTION[ObsKind.RECALL]
    prior = learned(case())
    noisy, quiet = case(), case()
    for i, p in enumerate(places[:40]):
        if i % 5 == 0:  # 8 sightings at places spread over the whole town
            noisy.apply(Seen(i, p.xy, 40.0, 600.0, 120.0, ObsKind.RECALL, det, 2.0))
        else:
            noisy.apply(NotSeen(i, p.xy, 40.0, 0.0, 900.0, ObsKind.RECALL, det))
        quiet.apply(NotSeen(i, p.xy, 40.0, 0.0, 900.0, ObsKind.RECALL, det))
    assert learned(noisy) > 2 * prior and learned(quiet) < prior

    far = case()
    far.apply(NotSeen(99, (-5000.0, -5000.0), 40.0, 0.0, 900.0, ObsKind.RECALL, det))
    assert abs(float(far.trace[-1]["evidence"]) - 1.0) < 1e-9


# ---------------------------------------------------------------- police routes
def _still(xy_by_particle: np.ndarray, steps: int = 20) -> np.ndarray:
    return np.repeat(xy_by_particle[None].astype(np.float32), steps, axis=0)


def test_officer_plan_splits_two_units_between_two_clusters() -> None:
    from searchlight.engine.planner import OfficerModel, plan_officers

    rng = np.random.default_rng(0)
    a = rng.normal([0.0, 0.0], 10.0, size=(500, 2))
    b = rng.normal([1500.0, 0.0], 10.0, size=(500, 2))
    future = _still(np.vstack([a, b]))
    w = np.full(1000, 1e-3)
    mid = np.array([750.0, 0.0])
    plan = plan_officers(future, w, [mid, mid], [], OfficerModel(6.0, 40.0, 0.5), 15.0, rng)
    xs = sorted(float(t[0]) for t in plan.targets)
    assert xs[0] < 100 and xs[1] > 1400  # one unit to each cluster
    assert plan.p_detect > 0.9 and abs(sum(plan.gains) - plan.p_detect) < 1e-9


def test_officer_plan_leaves_a_guarded_cluster_to_the_held_unit() -> None:
    from searchlight.engine.planner import OfficerModel, plan_officers

    rng = np.random.default_rng(1)
    a = rng.normal([0.0, 0.0], 10.0, size=(600, 2))  # more likely, but already guarded
    b = rng.normal([1500.0, 0.0], 10.0, size=(400, 2))
    future = _still(np.vstack([a, b]))
    held = [(np.array([0.0, 0.0]), np.array([0.0, 0.0]))]
    plan = plan_officers(
        future,
        np.full(1000, 1e-3),
        [np.array([700.0, 0.0])],
        held,
        OfficerModel(6.0, 40.0, 0.5),
        15.0,
        rng,
    )
    assert plan.targets[0][0] > 1400


def test_officer_plan_intercepts_where_the_person_will_be() -> None:
    from searchlight.engine.planner import OfficerModel, plan_officers

    rng = np.random.default_rng(2)
    # Everyone walks east at 1.2 m/s from x=0; the unit starts 600 m ahead of them,
    # off to the side. Driving to where they are now would arrive behind them.
    k = np.arange(1, 21)[:, None, None]
    start = rng.normal([0.0, 0.0], 5.0, size=(1, 400, 2))
    future = (start + np.array([1.2 * 15.0, 0.0]) * k).astype(np.float32)
    unit = np.array([600.0, 400.0])
    plan = plan_officers(
        future, np.full(400, 1 / 400), [unit], [], OfficerModel(6.0, 40.0, 0.5), 15.0, rng
    )
    assert plan.targets[0][0] > 100  # ahead of the walkers' current position
    assert plan.p_detect > 0.8
