"""Calibrate the walking model for a child with autism (see docs/calibration.md).

Targets, urban (Koester 2020, J. Search & Rescue 4(1), ISRID autism cases):
  distance from the last-seen point: 25% <= 0.4 km, 50% <= 1.0 km, 75% <= 2.1 km (n=31)
  found in or at water: 14% of urban finds (n=29)
Fixed from evidence, not fitted:
  half of elopements are goal-directed ("focused, with intent to go somewhere",
  Anderson et al. 2012, Pediatrics 130:870)
  walking speed: a school-age child's self-selected gait, about 1.15 m/s
Evaluated 2 h after last seen (mean search time for autism incidents: 1 h 43 min,
Koester 2020). Water: scripts/fetch_water.py.

    uv run python scripts/calibrate_autism.py data/towns/sf_big
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from searchlight.engine.motion import MotionModel, MotionParams
from searchlight.geo.osm import load_attractors, load_town

TARGET = {"q25": 400.0, "q50": 1000.0, "q75": 2100.0, "p_water": 0.14}
FIXED: dict[str, Any] = dict(
    speed_median_mps=1.15, speed_log_sigma=0.25, directed_fraction=0.5, directed_dist_log_sigma=0.75
)
WATER_REACH_M = 40.0
TOWN = sys.argv[1] if len(sys.argv) > 1 else "data/towns/sf_big"


def stats(cfg: tuple[float, float, float, float]) -> tuple[tuple[float, ...], dict[str, float]]:
    kappa, settle, dmed, share = cfg
    g, _, _ = load_town(TOWN)
    water = load_attractors(TOWN)["water"]
    water_xy = g.node_xy[np.asarray(sorted({n for f in water for n in f}))]
    tree = cKDTree(water_xy)
    mp = MotionParams(
        **FIXED,
        turn_kappa=kappa,
        settle_rate_per_min=settle,
        directed_dist_median_m=dmed,
        attractor_share=share,
    )
    m = MotionModel(g, mp, water)
    rng0 = np.random.default_rng(42)
    c = g.node_xy.mean(axis=0)
    near = np.flatnonzero(np.hypot(*(g.node_xy - c).T) < 600)
    dists, at_water = [], []
    for k, i in enumerate(rng0.choice(near, 4, replace=False)):
        rng = np.random.default_rng(k)
        s = m.init_particles(tuple(g.node_xy[i]), 2000, rng)
        o = m.positions(s).copy()
        for _ in range(int(7200 / 15)):
            m.step(s, 15.0, rng)
        pos = m.positions(s)
        dists.append(np.hypot(*(pos - o).T))
        at_water.append(tree.query(pos)[0] <= WATER_REACH_M)
    d = np.concatenate(dists)
    return cfg, {
        "q25": float(np.quantile(d, 0.25)),
        "q50": float(np.quantile(d, 0.5)),
        "q75": float(np.quantile(d, 0.75)),
        "p_water": float(np.mean(np.concatenate(at_water))),
    }


def loss(st: dict[str, float]) -> float:
    q = sum(np.log(st[k] / TARGET[k]) ** 2 for k in ("q25", "q50", "q75"))
    return float(q + 2 * (st["p_water"] - TARGET["p_water"]) ** 2 / 0.14)


if __name__ == "__main__":
    grid = list(
        itertools.product(
            # A coarse pass (kappa 1-3.5, settle 0.002-0.03/min, destination 1-4 km, water
            # share 0.25-0.9) found the optimum near (2.0, 0.008, 4000, 0.7-0.9); refine:
            [1.5, 2.0, 2.5],  # turn_kappa: straightness
            [0.006, 0.008, 0.011],  # settle rate per minute (median)
            [4000.0, 6000.0],  # destination distance median, m
            [0.6, 0.75, 0.9],  # share of goal-directed walkers heading for water
        )
    )
    with ProcessPoolExecutor(3) as ex:
        results = sorted(
            ((loss(st), cfg, st) for cfg, st in ex.map(stats, grid)), key=lambda r: r[0]
        )
    print("best configs: loss, (kappa, settle/min, destination median m, water share)")
    for lo, cfg, st in results[:8]:
        print(
            f"  {lo:.3f} {cfg}  q25={st['q25']:.0f} q50={st['q50']:.0f} q75={st['q75']:.0f} "
            f"at water={st['p_water']:.2f}"
        )
