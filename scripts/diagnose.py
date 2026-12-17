"""Where do failures come from? Run Searchlight on training incidents and attribute
every miss to detection (nobody could see him), inference (the posterior lost him),
or search (posterior right, officers didn't get there). Also computes the
phone-network ceiling: P(some business notices him within the first hour) if every
business were watching from the moment the search starts."""

from __future__ import annotations

import json
import sys

import numpy as np

from searchlight.engine.observations import DEFAULT_DETECTION, ObsKind
from searchlight.geo.osm import load_town
from searchlight.sim.evaluate import run_batch
from searchlight.sim.runner import IncidentConfig, make_incident
from searchlight.sim.world import World


def ceiling(town: str, seeds: list[int], cfg: IncidentConfig) -> list[float]:
    g, places, _ = load_town(town)
    out = []
    det = DEFAULT_DETECTION[ObsKind.WATCH]
    for seed in seeds:
        truth, subject, _, _ = make_incident(g, seed, cfg)
        world = World(places, truth, subject, np.random.default_rng(seed * 7919 + 1))
        a = cfg.report_delay_s + cfg.system_delay_s
        miss = 1.0
        for p in places:
            w = world.witness[p.place_id]
            tiv = truth.time_in_view(p.xy, p.radius_m, a, 3600.0)
            if tiv <= 0:
                continue
            pod = min(det.pod_max * w.pod_scale, 0.98) * (1 - np.exp(-tiv / det.tau_s))
            miss *= 1.0 - w.p_answer * pod
        out.append(1.0 - miss)
    return out


def main() -> None:
    town = sys.argv[1] if len(sys.argv) > 1 else "data/towns/sf_big"
    seeds = list(range(1000, 1020))
    cfg = IncidentConfig()
    rows = run_batch(town, seeds, ("searchlight",), cfg, workers=5)
    ceil = ceiling(town, seeds, cfg)

    seen = [u for r in rows for u in r["seen_updates"]]
    real = [u for u in seen if u["real"]]
    fake = [u for u in seen if not u["real"]]

    def q(xs: list[float]) -> str:
        return "n/a" if not xs else f"median {np.median(xs):.3g} (p10 {np.quantile(xs, 0.1):.3g})"

    print(f"sightings: {len(real)} real, {len(fake)} false")
    print(f"  particles informed by a REAL sighting: {q([u['support'] for u in real])}")
    print(f"  ESS after a REAL sighting (fraction): {q([u['ess_after'] for u in real])}")
    print(f"  ESS after a FALSE sighting (fraction): {q([u['ess_after'] for u in fake])}")
    near = np.array([d for r in rows for d in r["near_m"]])
    mass = np.array([m for r in rows for m in r["mass150"]])
    print(
        f"checkpoints: {near.size}; nearest particle >100 m from truth in {np.mean(near > 100):.0%};"
        f" >300 m in {np.mean(near > 300):.0%}; mass within 150 m of truth: median {np.median(mass):.3f}"
    )

    print(
        "\nper incident (found? | t | real/false sightings | ceiling P(sighting by 60m) | final mass@truth):"
    )
    cats = {"found": 0, "detection": 0, "inference": 0, "search": 0}
    for r, c in zip(sorted(rows, key=lambda r: r["seed"]), ceil, strict=True):
        n_real = sum(u["real"] for u in r["seen_updates"])
        n_fake = len(r["seen_updates"]) - n_real
        last_mass = r["mass150"][-1] if r["mass150"] else float("nan")
        if r["found"] and r["t_found_s"] <= 3600:
            cat = "found"
        elif n_real == 0:
            cat = "detection"
        elif last_mass < 0.05:
            cat = "inference"
        else:
            cat = "search"
        cats[cat] += 1
        print(
            f"  seed {r['seed']}: {'FOUND' if r['found'] else '-----'} {r['t_found_s'] / 60:5.0f}m | "
            f"{n_real}/{n_fake} | {c:.2f} | {last_mass:.3f} | {cat} | mode={r['truth_mode']}"
        )
    print("\nwithin-1h outcome attribution:", json.dumps(cats))
    print(f"mean ceiling P(some business could notice him by 60 min): {np.mean(ceil):.2f}")


if __name__ == "__main__":
    main()
