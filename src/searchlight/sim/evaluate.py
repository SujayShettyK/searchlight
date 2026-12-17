"""Batch evaluation: many simulated incidents, every strategy on the same incidents.

Reports, per strategy:
  * share found within 30 / 60 / 120 / 240 minutes of going missing,
  * median time to find (Kaplan-Meier style: censored at the horizon),
  * calls placed, phone cost,
  * true and false sightings,
and paired comparisons (same incident, different strategy) with bootstrap confidence
intervals, plus a calibration check of the posterior (PIT coverage).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from searchlight.geo.osm import load_attractors, load_town
from searchlight.sim.runner import STRATEGIES, IncidentConfig, run_incident

_TOWN: tuple[Any, Any, Any] | None = None  # per-process cache


def _init(town_path: str) -> None:
    global _TOWN
    g, places, _ = load_town(town_path)
    _TOWN = (g, places, load_attractors(town_path))


def _run(args: tuple[int, str, IncidentConfig]) -> dict[str, Any]:
    seed, strategy, cfg = args
    assert _TOWN is not None
    g, places, attractors = _TOWN
    t0 = time.time()
    r = run_incident(g, places, seed, strategy, cfg, attractors)
    d = asdict(r)
    d["wall_s"] = time.time() - t0
    d.pop("log", None)
    return d


def run_batch(
    town_path: str,
    seeds: list[int],
    strategies: tuple[str, ...] = STRATEGIES,
    cfg: IncidentConfig | None = None,
    workers: int | None = None,
    out: str | Path | None = None,
) -> list[dict[str, Any]]:
    cfg = cfg or IncidentConfig()
    jobs = [(s, st, cfg) for s in seeds for st in strategies]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(town_path,)) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    if out:
        Path(out).write_text(json.dumps(rows))
    return rows


# ---------------------------------------------------------------------------- stats
def _km_median(times: np.ndarray, found: np.ndarray, horizon: float) -> float:
    """Median time-to-find from the empirical survival curve (no censoring before the
    horizon, so this is the plain median when > 50% are found, else +inf)."""
    t = np.where(found, times, np.inf)
    return float(np.median(t)) if found.mean() >= 0.5 else float("inf")


def _boot_ci(
    x: np.ndarray, fn: Callable[[np.ndarray], Any], n: int = 4000, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    stats = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def summarise(rows: list[dict[str, Any]], horizon_s: float = 4 * 3600.0) -> str:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["strategy"], []).append(r)
    lines = [
        "| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls "
        "| cost/incident | true / false sightings |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for st in STRATEGIES:
        rs = sorted(by.get(st, []), key=lambda r: r["seed"])
        if not rs:
            continue
        t = np.array([r["t_found_s"] for r in rs])
        f = np.array([r["found"] for r in rs])
        share = [np.mean(f & (t <= m * 60)) for m in (30, 60, 120, 240)]
        med = _km_median(t, f, horizon_s)
        lines.append(
            f"| {st} | {len(rs)} | "
            + " | ".join(f"{s:.0%}" for s in share)
            + f" | {'>4h' if np.isinf(med) else f'{med / 60:.0f} min'}"
            + f" | {np.mean([r['calls'] for r in rs]):.0f}"
            + f" | ${np.mean([r['cost_usd'] for r in rs]):.2f}"
            + f" | {np.mean([r['true_reports'] for r in rs]):.1f}"
            + f" / {np.mean([r['false_reports'] for r in rs]):.1f} |"
        )

    # Paired comparisons on the same incidents.
    lines.append("")
    lines.append("Paired comparison (same incidents):")

    def pair(a: str, b: str) -> None:
        ra = {r["seed"]: r for r in by.get(a, [])}
        rb = {r["seed"]: r for r in by.get(b, [])}
        common = sorted(set(ra) & set(rb))
        if not common:
            return
        fa = np.array([ra[s]["found"] and ra[s]["t_found_s"] <= 3600 for s in common], float)
        fb = np.array([rb[s]["found"] and rb[s]["t_found_s"] <= 3600 for s in common], float)
        diff = fa - fb
        lo, hi = _boot_ci(diff, np.mean)
        ta = np.array([ra[s]["t_found_s"] for s in common])
        tb = np.array([rb[s]["t_found_s"] for s in common])
        faster = np.mean(ta < tb)
        lines.append(
            f"- {a} vs {b}: found-within-1h {fa.mean():.0%} vs {fb.mean():.0%}, "
            f"difference {diff.mean():+.0%} (95% CI {lo:+.0%} to {hi:+.0%}); "
            f"{a} faster in {faster:.0%} of incidents"
        )

    pair("searchlight", "broadcast")
    pair("searchlight", "broadcast_bayes")
    pair("broadcast_bayes", "broadcast")
    pair("searchlight", "canvass")
    pair("combined", "broadcast")

    pits = np.array([p for r in rows if r["strategy"] == "searchlight" for p in r["pit"]])
    if pits.size:
        lines.append("")
        lines.append(
            f"Calibration (searchlight posterior, {pits.size} checkpoints): truth inside the "
            f"50% region {np.mean(pits <= 0.5):.0%} of the time (ideal 50%), inside the 90% "
            f"region {np.mean(pits <= 0.9):.0%} (ideal 90%)."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="data/towns/sf_big")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results/eval.json")
    ap.add_argument("--subject", default="dementia", help="dementia or autism_child")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = IncidentConfig.for_subject(a.subject)
    seeds = list(range(a.start, a.start + a.n))
    rows = run_batch(a.town, seeds, cfg=cfg, workers=a.workers, out=a.out)
    print(summarise(rows))
    print(f"\n{len(rows)} runs in {time.time() - t0:.0f}s")
