"""System-lever ablations on the held-out test incidents (seeds 2000-2059).

* early_start: the family starts Searchlight 5 minutes after noticing (one tap, with a
  pre-registered Herbert-Protocol profile) instead of ~20 minutes via police intake.
* more_lines: 5 calls/second and 100 simultaneous lines (Twilio allows up to 30 CPS
  self-serve with a Business Profile) instead of 1 CPS / 40 lines.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from searchlight.sim.evaluate import run_batch
from searchlight.sim.runner import IncidentConfig

SEEDS = list(range(2000, 2060))
CONFIGS = {
    "early_start": replace(IncidentConfig(), report_delay_s=300.0, officer_delay_s=900.0),
    "more_lines": replace(IncidentConfig(), cps=5.0, lines=100),
}


def main() -> None:
    out = {}
    for name, cfg in CONFIGS.items():
        t0 = time.time()
        rows = run_batch("data/towns/sf_big", SEEDS, ("searchlight", "combined"), cfg, workers=5)
        Path(f"results/ablation_{name}.json").write_text(json.dumps(rows))
        for st in ("searchlight", "combined"):
            rs = [r for r in rows if r["strategy"] == st]
            f1 = np.mean([r["found"] and r["t_found_s"] <= 3600 for r in rs])
            f4 = np.mean([r["found"] for r in rs])
            med = np.median([r["t_found_s"] if r["found"] else np.inf for r in rs])
            out[f"{name}/{st}"] = {
                "found_1h": f1,
                "found_4h": f4,
                "median_min": med / 60,
                "calls": np.mean([r["calls"] for r in rs]),
                "cost": np.mean([r["cost_usd"] for r in rs]),
            }
            print(
                name, st, json.dumps(out[f"{name}/{st}"]), f"({time.time() - t0:.0f}s)", flush=True
            )
    Path("results/ablations.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
