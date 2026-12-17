"""Fetch the water a wandering child can reach, for the autism profile's attractors.

Children with autism who wander are drawn to water: drowning is 63-91% of their deaths
(NCMEC 2021; McIlwain & Fournier 2012) and 14% of urban finds are in water (Koester
2020). This saves, per water feature within the town, the street nodes within reach of
its edge: data/towns/<town>/attractors.json. Data: OpenStreetMap contributors (ODbL),
via the public Overpass API.

    uv run python scripts/fetch_water.py data/towns/sf_big
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
from pyproj import Transformer

from searchlight.geo.osm import load_town

OVERPASS = (  # the main instance first, then public mirrors
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
REACH_M = 40.0  # a street node this close to the water's edge leads to it

QUERY = """[out:json][timeout:90];
(
  way["natural"="water"](around:{r},{lat},{lon});
  relation["natural"="water"](around:{r},{lat},{lon});
  way["leisure"="swimming_pool"](around:{r},{lat},{lon});
  way["natural"="coastline"](around:{r},{lat},{lon});
  way["waterway"~"^(river|stream|canal)$"](around:{r},{lat},{lon});
);
out geom;"""


def reachable(tags: dict[str, str]) -> bool:
    """Open water a person on foot can get to: not piped underground (most of San
    Francisco's creeks run in culverts), not covered, not a fenced utility basin."""
    if tags.get("tunnel") or tags.get("location") == "underground" or tags.get("covered") == "yes":
        return False
    return tags.get("water") not in {"wastewater", "reservoir", "basin"}


def kind_of(tags: dict[str, str]) -> str:
    if tags.get("leisure") == "swimming_pool":
        return "pool"
    if tags.get("natural") == "coastline":
        return "shore"
    if "waterway" in tags:
        return "creek"
    return tags.get("water", "pond")


def main(town_dir: Path) -> None:
    graph, _, meta = load_town(town_dir)
    q = QUERY.format(r=int(meta.dist_m), lat=meta.center_lat, lon=meta.center_lon)
    data = None
    for url in OVERPASS:
        try:
            resp = httpx.post(
                url,
                data={"data": q},
                timeout=120,
                headers={"User-Agent": "searchlight-research/0.1"},
            )
            resp.raise_for_status()
            data = resp.json()
            break
        except (httpx.HTTPError, ValueError) as e:
            print(f"{url}: {type(e).__name__}, trying the next server")
    if data is None:
        raise SystemExit("no Overpass server answered")
    to_xy = Transformer.from_crs("EPSG:4326", meta.crs, always_xy=True)
    features = []
    for el in data["elements"]:
        pts = el.get("geometry") or [
            p for m in el.get("members", []) for p in m.get("geometry", [])
        ]
        if not pts or not reachable(el.get("tags", {})):
            continue
        lon = np.array([p["lon"] for p in pts])
        lat = np.array([p["lat"] for p in pts])
        x, y = to_xy.transform(lon, lat)
        nodes = set()
        for xy in zip(x, y, strict=True):
            n = graph.nearest_node(xy)
            if np.hypot(*(graph.node_xy[n] - np.asarray(xy))) <= REACH_M:
                nodes.add(int(n))
        if nodes:
            tags = el.get("tags", {})
            features.append(
                {"kind": kind_of(tags), "name": tags.get("name", ""), "nodes": sorted(nodes)}
            )
    (town_dir / "attractors.json").write_text(json.dumps({"water": features}, indent=1))
    kinds: dict[str, int] = {}
    for f in features:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    print(f"{town_dir.name}: {len(features)} reachable water features {kinds}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(Path(d))
