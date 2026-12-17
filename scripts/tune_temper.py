"""Tune likelihood tempering for calibration on TRAINING incidents only.

Seeds 1000-1029 are training; the headline evaluation uses disjoint seeds. For each
(seen_temper, notseen_temper) we run Searchlight and report posterior calibration
(share of checkpoints where the truth lies inside the 50% / 90% credible region) and
the share found within one hour.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from searchlight.sim.evaluate import run_batch
from searchlight.sim.runner import IncidentConfig


def main() -> None:
    town = sys.argv[1] if len(sys.argv) > 1 else "data/towns/sf_big"
    seeds = list(range(1000, 1030))
    out = []
    for st, nt in itertools.product([1.0, 0.5, 0.25], [1.0, 0.5]):
        t0 = time.time()
        cfg = replace(IncidentConfig(), seen_temper=st, notseen_temper=nt)
        rows = run_batch(town, seeds, ("searchlight",), cfg, workers=6)
        pits = np.array([p for r in rows for p in r["pit"]])
        found1h = np.mean([r["found"] and r["t_found_s"] <= 3600 for r in rows])
        found4h = np.mean([r["found"] for r in rows])
        res = {
            "seen_temper": st,
            "notseen_temper": nt,
            "cov50": float(np.mean(pits <= 0.5)),
            "cov90": float(np.mean(pits <= 0.9)),
            "found_1h": float(found1h),
            "found_4h": float(found4h),
            "calls": float(np.mean([r["calls"] for r in rows])),
            "wall_s": time.time() - t0,
        }
        out.append(res)
        print(json.dumps(res), flush=True)
    Path("results/tune_temper.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
