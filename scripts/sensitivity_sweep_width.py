"""Sensitivity of the held-out results to the police sweep width (an assumption).
Seeds 3000-3059 per profile; robocall, control and Searchlight; W = 30 m and 75 m
(central value 54 m is results/eval_v4_*). Prints found-within-1h and paired gaps."""

import dataclasses

import numpy as np

from searchlight.sim.evaluate import run_batch
from searchlight.sim.officers import OfficerConfig
from searchlight.sim.runner import IncidentConfig

S = "results/"
SEEDS = list(range(3000, 3060))
STRATS = ("broadcast", "broadcast_bayes", "searchlight")


def within(rows, strat, m=60):
    by = {r["seed"]: r for r in rows if r["strategy"] == strat}
    return np.array([by[s]["found"] and by[s]["t_found_s"] <= m * 60 for s in SEEDS], float)


def gap(a, b, rng):
    d = a - b
    bs = [rng.choice(d, d.size).mean() for _ in range(4000)]
    return f"{d.mean() * 100:+.0f} ({np.percentile(bs, 2.5) * 100:+.0f} to {np.percentile(bs, 97.5) * 100:+.0f})"


if __name__ == "__main__":
    for width in (30.0, 75.0):
        for subject, tag in (("dementia", "dementia"), ("autism_child", "child")):
            cfg = IncidentConfig.for_subject(subject)
            cfg = dataclasses.replace(cfg, officers=OfficerConfig(sweep_width_m=width))
            out = S + f"sens_{tag}_w{int(width)}.json"
            rows = run_batch(
                "data/towns/sf_big", SEEDS, strategies=STRATS, cfg=cfg, workers=5, out=out
            )
            rng = np.random.default_rng(0)
            bc, bb, sl = (within(rows, s) for s in STRATS)
            print(
                f"W={width:.0f} {tag:8s} within 1h: robocall {bc.mean() * 100:.0f}%  control {bb.mean() * 100:.0f}%  "
                f"searchlight {sl.mean() * 100:.0f}%  | SL-robocall {gap(sl, bc, rng)}  SL-control {gap(sl, bb, rng)}",
                flush=True,
            )
