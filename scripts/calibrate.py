"""Calibrate the motion prior (and check the truth simulator) against published
lost-person data for dementia (see docs/calibration.md).

Targets (urban, people on foot):
  distance from last-seen point at ~2 h: 25% <= 0.3 km, 50% <= 1.1 km   (ISRID urban, Koester 2008)
  share within 1 mile (1.6 km) for walkers: ~53%                          (Rowe et al. 2011)
  median time mobile before stopping: under ~1 h  (Koester 2008: "half mobile < 1 h")
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

from searchlight.engine.motion import MotionModel, MotionParams
from searchlight.geo.osm import load_town
from searchlight.sim.truth import simulate_truth

TARGET = {"q25": 300.0, "q50": 1100.0, "p_within_1mi": 0.53, "mobile_median_min": 40.0}
# Mobility: ISRID dementia hours mobile 25/50/75/95% = 0 / 0.25 / 3.8 / 18 h (Koester
# 2008, small n) and "half ... mobile for less than an hour": target a median of ~40 min.


_MODELS: dict[tuple[float, float], MotionModel] = {}


def model_for(g, mp: MotionParams) -> MotionModel:
    """Turn tables depend only on kappa and the U-turn penalty; reuse them."""
    key = (mp.turn_kappa, mp.uturn_penalty)
    if key not in _MODELS:
        _MODELS[key] = MotionModel(g, mp)
    m = _MODELS[key]
    m.params = mp
    return m


def prior_stats(g, mp: MotionParams, starts, t_eval=7200.0, n=3000, dt=15.0, seed=0):
    dists, mobile_t = [], []
    for k, xy in enumerate(starts):
        rng = np.random.default_rng(seed + k)
        m = model_for(g, mp)
        s = m.init_particles(xy, n, rng)
        o = m.positions(s).copy()
        stop_at = np.full(n, np.nan)
        for i in range(int(t_eval / dt)):
            m.step(s, dt, rng)
            newly = s.stationary & np.isnan(stop_at)
            stop_at[newly] = (i + 1) * dt
        dists.append(np.hypot(*(m.positions(s) - o).T))
        mobile_t.append(np.where(np.isnan(stop_at), t_eval, stop_at))
    d = np.concatenate(dists)
    mt = np.concatenate(mobile_t)
    return {
        "q25": float(np.quantile(d, 0.25)),
        "q50": float(np.quantile(d, 0.5)),
        "q75": float(np.quantile(d, 0.75)),
        "p_within_1mi": float(np.mean(d <= 1609)),
        "mobile_median_min": float(np.median(mt) / 60),
    }


def loss(st):
    return (
        np.log(st["q25"] / TARGET["q25"]) ** 2
        + np.log(st["q50"] / TARGET["q50"]) ** 2
        + 4 * (st["p_within_1mi"] - TARGET["p_within_1mi"]) ** 2
    )


def main() -> None:
    g, _, _ = load_town(sys.argv[1] if len(sys.argv) > 1 else "data/towns/sf_big")
    rng = np.random.default_rng(42)
    c = g.node_xy.mean(axis=0)
    near = np.flatnonzero(np.hypot(*(g.node_xy - c).T) < 600)
    starts = [tuple(g.node_xy[i]) for i in rng.choice(near, 4, replace=False)]

    base = dict(speed_median_mps=0.72, speed_log_sigma=0.27)  # Allali 2016 gait data
    grid = itertools.product(
        [2.0, 3.5], [0.6, 0.8], [2200.0, 3200.0], [0.75], [0.012, 0.02, 0.035], [0.8, 1.3]
    )
    results = []
    for kappa, frac, dmed, dsig, settle, ssig in grid:
        mp = MotionParams(
            **base,
            turn_kappa=kappa,
            directed_fraction=frac,
            directed_dist_median_m=dmed,
            directed_dist_log_sigma=dsig,
            settle_rate_per_min=settle,
            settle_rate_log_sigma=ssig,
        )
        st = prior_stats(g, mp, starts)
        results.append((loss(st), kappa, frac, (dmed, dsig), (settle, ssig), st))
    results.sort(key=lambda r: r[0])
    print(
        "best prior configs (loss, kappa, directed_frac, (directed median, log-sigma), settle/min):"
    )
    for r in results[:6]:
        st = r[5]
        print(
            f"  {r[0]:.3f}  k={r[1]} f={r[2]} d={r[3]} s={r[4]}  q25={st['q25']:.0f} "
            f"q50={st['q50']:.0f} q75={st['q75']:.0f} P(<1mi)={st['p_within_1mi']:.2f} "
            f"mobile_med={st['mobile_median_min']:.0f}min"
        )

    # Truth simulator check on the same statistics.
    d, mob = [], []
    for k in range(200):
        r = np.random.default_rng(1000 + k)
        xy = tuple(g.node_xy[r.choice(near)])
        tr = simulate_truth(g, xy, 7200.0, r)
        d.append(np.hypot(*(tr.xy[-1] - np.asarray(xy))))
        moved = np.hypot(*np.diff(tr.xy, axis=0).T) > 1e-6
        last = np.flatnonzero(moved)
        mob.append((last[-1] + 1) * tr.dt / 60 if last.size else 0.0)
    d = np.asarray(d)
    print(
        f"truth simulator: q25={np.quantile(d, 0.25):.0f} q50={np.quantile(d, 0.5):.0f} "
        f"q75={np.quantile(d, 0.75):.0f} P(<1mi)={np.mean(d <= 1609):.2f} "
        f"last-move median={np.median(mob):.0f}min"
    )


if __name__ == "__main__":
    main()
