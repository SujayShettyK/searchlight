"""Does planning in smaller, faster cycles beat one big wave per minute?
Same calls/second; only the batch size and replanning frequency change. Training
incidents only (seeds 1000-1029); a winner is then confirmed on held-out seeds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from searchlight.sim.evaluate import run_batch
from searchlight.sim.runner import IncidentConfig

SEEDS = list(range(1000, 1030))


def f1(r: dict) -> float:
    return float(r["found"] and r["t_found_s"] <= 3600)


def main() -> None:
    rows = {}
    for every in (60.0, 30.0, 15.0):
        cfg = replace(IncidentConfig(), plan_every_s=every)
        rows[every] = {
            r["seed"]: r
            for r in run_batch("data/towns/sf_big", SEEDS, ("searchlight",), cfg, workers=5)
        }
        rs = list(rows[every].values())
        print(
            f"plan every {every:>4.0f}s: found<=1h {np.mean([f1(r) for r in rs]):.0%}, <=4h {np.mean([r['found'] for r in rs]):.0%}, "
            f"median {np.median([r['t_found_s'] for r in rs]) / 60:.0f} min, calls {np.mean([r['calls'] for r in rs]):.0f}",
            flush=True,
        )
    rng = np.random.default_rng(0)
    for every in (30.0, 15.0):
        d = np.array([f1(rows[every][s]) - f1(rows[60.0][s]) for s in SEEDS])
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        lo, hi = np.quantile(b, [0.025, 0.975])
        print(f"{every:.0f}s vs 60s: found<=1h {d.mean():+.0%} (95% CI {lo:+.0%} to {hi:+.0%})")
    Path("results/exp_cadence.json").write_text(
        json.dumps({str(k): list(v.values()) for k, v in rows.items()})
    )


if __name__ == "__main__":
    main()
