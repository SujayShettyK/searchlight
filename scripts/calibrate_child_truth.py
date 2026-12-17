"""Calibrate the simulation's true walk for a child with autism (docs/calibration.md).

The evaluation's "reality". Same targets as the engine's walking prior
(scripts/calibrate_autism.py), but its own mechanics (sim/truth.py), so the engine is
not graded on its own assumptions.

Targets, urban (Koester 2020, J. Search & Rescue 4(1), ISRID autism cases):
  distance from the last-seen point: 25% <= 0.4 km, 50% <= 1.0 km, 75% <= 2.1 km (n=31)
  found in or at water: 14% of urban finds (n=29)
Evaluated 2 h after last seen, as the engine's prior. Water: scripts/fetch_water.py.

    uv run python scripts/calibrate_child_truth.py data/towns/sf_big
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from searchlight.geo.osm import load_attractors, load_town
from searchlight.sim.truth import ChildTruthCal, TruthParams, simulate_truth

TARGET = {"q25": 400.0, "q50": 1000.0, "q75": 2100.0, "p_water": 0.14}
WATER_REACH_M = 40.0
N_WALKS = 150
TOWN = sys.argv[1] if len(sys.argv) > 1 else "data/towns/sf_big"


def stats(cfg: tuple[float, float, float, float]) -> tuple[tuple[float, ...], dict[str, float]]:
    share, scale, gmax, settle = cfg
    g, _, _ = load_town(TOWN)
    water = load_attractors(TOWN)["water"]
    tree = cKDTree(g.node_xy[np.asarray(sorted({n for f in water for n in f}))])
    cal = ChildTruthCal(share, scale, gmax, settle)
    c = g.node_xy.mean(axis=0)
    near = np.flatnonzero(np.hypot(*(g.node_xy - c).T) < 600)  # as make_incident
    starts = np.random.default_rng(42).choice(near, N_WALKS)
    d, wet = [], []
    for k, node in enumerate(starts):  # common random numbers across configurations
        rng = np.random.default_rng(1000 + k)
        p = TruthParams.sample_child(g, int(node), rng, water, cal)
        t = simulate_truth(g, tuple(g.node_xy[node]), 7200.0, rng, params=p)
        end = t.at(7200.0)
        d.append(float(np.hypot(*(end - g.node_xy[node]))))
        wet.append(bool(tree.query(end)[0] <= WATER_REACH_M))
    a = np.asarray(d)
    return cfg, {
        "q25": float(np.quantile(a, 0.25)),
        "q50": float(np.quantile(a, 0.5)),
        "q75": float(np.quantile(a, 0.75)),
        "p_water": float(np.mean(wet)),
    }


def loss(st: dict[str, float]) -> float:
    q = sum(np.log(st[k] / TARGET[k]) ** 2 for k in ("q25", "q50", "q75"))
    return float(q + 2 * (st["p_water"] - TARGET["p_water"]) ** 2 / 0.14)


if __name__ == "__main__":
    grid = list(
        itertools.product(
            [0.4, 0.6, 0.8],  # share of goal-directed children making for water
            [1000.0, 2500.0],  # water distance preference scale, m
            [3000.0, 5000.0],  # other destinations: ring up to this, m
            [0.004, 0.008, 0.016],  # settle rate per minute (median)
        )
    )
    with ProcessPoolExecutor(3) as ex:
        results = sorted(
            ((loss(st), cfg, st) for cfg, st in ex.map(stats, grid)), key=lambda r: r[0]
        )
    print("best: loss, (water share, water scale m, goal ring max m, settle/min)")
    for lo, cfg, st in results[:8]:
        print(
            f"  {lo:.3f} {cfg}  q25={st['q25']:.0f} q50={st['q50']:.0f} q75={st['q75']:.0f} "
            f"at water={st['p_water']:.2f}"
        )
