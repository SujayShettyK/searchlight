"""Build a town (street graph + phone-reachable places) from OpenStreetMap.

Real street geometry and real business locations/categories; business *names* in the
simulation are fictional so a demo never puts words in a real business's mouth.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from searchlight.engine.case import Place
from searchlight.geo.graph import StreetGraph

# Category -> (p_answer, p_camera, view radius m). Assumptions; see docs/calibration.md.
CATEGORY_PROFILE: dict[str, tuple[float, float, float]] = {
    "convenience": (0.85, 0.80, 35.0),
    "supermarket": (0.60, 0.90, 40.0),
    "pharmacy": (0.70, 0.90, 35.0),
    "fuel": (0.80, 0.95, 45.0),
    "cafe": (0.70, 0.50, 35.0),
    "restaurant": (0.60, 0.40, 30.0),
    "fast_food": (0.70, 0.60, 35.0),
    "bar": (0.45, 0.50, 30.0),
    "bank": (0.55, 0.95, 35.0),
    "laundry": (0.65, 0.40, 30.0),
    "hairdresser": (0.75, 0.20, 30.0),
    "bakery": (0.75, 0.40, 30.0),
    "clothes": (0.60, 0.60, 30.0),
    "hardware": (0.65, 0.60, 30.0),
    "library": (0.65, 0.60, 40.0),
    "clinic": (0.50, 0.60, 35.0),
    "post_office": (0.50, 0.80, 35.0),
    "community_centre": (0.55, 0.40, 35.0),
    "other_shop": (0.65, 0.50, 30.0),
}

AMENITIES = {
    "cafe",
    "restaurant",
    "fast_food",
    "bar",
    "pub",
    "pharmacy",
    "bank",
    "fuel",
    "library",
    "clinic",
    "doctors",
    "post_office",
    "community_centre",
    "ice_cream",
}
SHOP_MAP = {
    "convenience": "convenience",
    "supermarket": "supermarket",
    "chemist": "pharmacy",
    "laundry": "laundry",
    "dry_cleaning": "laundry",
    "hairdresser": "hairdresser",
    "beauty": "hairdresser",
    "bakery": "bakery",
    "clothes": "clothes",
    "shoes": "clothes",
    "hardware": "hardware",
    "doityourself": "hardware",
    "alcohol": "convenience",
    "greengrocer": "convenience",
    "deli": "convenience",
}
AMENITY_MAP = {"pub": "bar", "doctors": "clinic", "ice_cream": "cafe"}

_SURNAMES = (
    "Alvarez", "Nguyen", "Okafor", "Romano", "Chen", "Delgado", "Kowalski", "Haddad",
    "Murphy", "Tanaka", "Silva", "Ortiz", "Novak", "Patel", "Reyes", "Kim", "Moreno",
    "Fischer", "Costa", "Mendoza", "Sato", "Russo", "Ibarra", "Brennan", "Lindqvist",
    "Adeyemi", "Castillo", "Duarte", "Farouk", "Galvez", "Hollis", "Jaramillo", "Katz",
    "Leung", "Marin", "Navarro", "Ochoa", "Price", "Quinn", "Salazar",
)  # fmt: skip
_PLACE_WORDS = (
    "Mission", "Valencia", "Dolores", "Castro", "Noe", "Bernal", "Guerrero", "Bay",
    "Harbor", "Hilltop", "Corner", "Sunrise", "Golden", "Lucky", "Little", "Blue", "Green",
    "Red", "Silver", "Twin", "Fog", "Cable", "Bright", "Old",
)  # fmt: skip
_NOUNS = (
    "Door", "Gate", "Lantern", "Sparrow", "Oak", "Pine", "Anchor", "Bell", "Fern", "Rose",
    "Owl", "Kite", "Lamp", "Bridge", "Hill", "Wave", "Star", "Moon", "Leaf", "Window",
)  # fmt: skip
_INSTITUTIONS = frozenset({"library", "post_office", "community_centre", "bank", "clinic"})

_KIND = {
    "convenience": "Market",
    "supermarket": "Grocery",
    "pharmacy": "Pharmacy",
    "fuel": "Gas",
    "cafe": "Cafe",
    "restaurant": "Kitchen",
    "fast_food": "Taqueria",
    "bar": "Tavern",
    "bank": "Credit Union",
    "laundry": "Laundromat",
    "hairdresser": "Salon",
    "bakery": "Bakery",
    "clothes": "Outfitters",
    "hardware": "Hardware",
    "library": "Branch Library",
    "clinic": "Clinic",
    "post_office": "Post Office",
    "community_centre": "Community Center",
    "other_shop": "Shop",
}


def fictional_names(categories: list[str], seed: int) -> list[str]:
    """Unique, reproducible made-up names for businesses of the given categories, in
    order. Locations and categories are real; names are invented so that no real
    business is named. Natural forms come first ("Alvarez's Cafe", "Mission Cafe"),
    then pairings ("Blue Lantern Cafe", "Nguyen & Okafor Cafe")."""
    rng = np.random.default_rng(seed)
    pools: dict[str, list[str]] = {}
    out: list[str] = []
    for cat in categories:
        if cat not in pools:
            kind = _KIND[cat]
            tiers = [
                [] if cat in _INSTITUTIONS else [f"{s}'s {kind}" for s in _SURNAMES],
                [f"{w} {kind}" for w in _PLACE_WORDS],
                [f"{w} {n} {kind}" for w in _PLACE_WORDS for n in _NOUNS],
                [f"{a} & {b} {kind}" for a in _SURNAMES for b in _SURNAMES if a != b],
            ]
            pool: list[str] = []
            for tier in tiers:
                pool.extend(tier[int(k)] for k in rng.permutation(len(tier)))
            pools[cat] = pool[::-1]  # taken from the end: natural forms first
        if not pools[cat]:
            raise ValueError(f"too many {cat} places to name uniquely")
        out.append(pools[cat].pop())
    return out


def town_seed(name: str) -> int:
    """A stable seed per town (Python's str hash changes between runs)."""
    return zlib.crc32(name.encode())


@dataclass(frozen=True, slots=True)
class TownMeta:
    name: str
    center_lat: float
    center_lon: float
    dist_m: float
    crs: str


def fetch_town(name: str, lat: float, lon: float, dist_m: float, out_dir: str | Path) -> Path:
    """Download and cache a town. Requires the ``geo`` extra (osmnx)."""
    import osmnx as ox

    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    g = ox.graph_from_point((lat, lon), dist=dist_m, network_type="walk", simplify=False)
    g = ox.project_graph(g)
    crs = str(g.graph["crs"])
    ids = list(g.nodes)
    index = {n: i for i, n in enumerate(ids)}
    node_xy = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in ids], dtype=np.float64)
    pairs = [(index[u], index[v]) for u, v in g.edges()]
    graph = StreetGraph.from_edge_list(node_xy, pairs, crs=crs)
    graph.save(out / "graph.npz")

    tags: dict[str, bool | str | list[str]] = {"shop": True, "amenity": sorted(AMENITIES)}
    feats = ox.features_from_point((lat, lon), tags=tags, dist=dist_m).to_crs(crs)
    feats_ll = feats.to_crs(4326)
    places: list[dict[str, object]] = []
    for i, (geom, geom_ll, (_, row)) in enumerate(
        zip(feats.geometry, feats_ll.geometry, feats.iterrows(), strict=True)
    ):
        cat = _category(row)
        if cat is None:
            continue
        c = geom.centroid
        edge, off = graph.nearest_edge((c.x, c.y))
        view = graph.edge_point(np.array([edge]), np.array([off]))[0]
        if np.hypot(view[0] - c.x, view[1] - c.y) > 60:  # set back from any walkable street
            continue
        pa, pc, r = CATEGORY_PROFILE[cat]
        places.append(
            {
                "place_id": len(places),
                "name": "",  # named below, once all categories are known
                "category": cat,
                "xy": [float(view[0]), float(view[1])],
                "lat": float(geom_ll.centroid.y),
                "lon": float(geom_ll.centroid.x),
                "phone": f"+1555{len(places):07d}",
                "radius_m": r,
                "p_answer": pa,
                "p_camera": pc,
                "osm_index": i,
            }
        )
    names = fictional_names([str(p["category"]) for p in places], town_seed(name))
    for p, n in zip(places, names, strict=True):
        p["name"] = n
    (out / "places.json").write_text(json.dumps(places, indent=1))
    (out / "meta.json").write_text(json.dumps(asdict(TownMeta(name, lat, lon, dist_m, crs))))
    return out


def _category(row: Any) -> str | None:
    shop, amenity = row.get("shop"), row.get("amenity")
    if isinstance(amenity, str) and amenity in AMENITIES:
        a = AMENITY_MAP.get(amenity, amenity)
        return a if a in CATEGORY_PROFILE else None
    if isinstance(shop, str) and shop not in ("vacant", "no"):
        return SHOP_MAP.get(shop, "other_shop")
    return None


def load_attractors(path: str | Path) -> dict[str, tuple[tuple[int, ...], ...]]:
    """Attractor features of a town (scripts/fetch_water.py), by kind: each feature is
    the street nodes that reach it. Empty if the town has none."""
    f = Path(path) / "attractors.json"
    if not f.exists():
        return {}
    raw = json.loads(f.read_text())
    return {k: tuple(tuple(int(n) for n in feat["nodes"]) for feat in v) for k, v in raw.items()}


def load_town(path: str | Path) -> tuple[StreetGraph, list[Place], TownMeta]:
    path = Path(path)
    graph = StreetGraph.load(path / "graph.npz")
    raw = json.loads((path / "places.json").read_text())
    places = [
        Place(
            place_id=int(p["place_id"]),
            name=str(p["name"]),
            category=str(p["category"]),
            xy=(float(p["xy"][0]), float(p["xy"][1])),
            phone=str(p["phone"]),
            radius_m=float(p["radius_m"]),
            p_answer=float(p["p_answer"]),
            p_camera=float(p["p_camera"]),
        )
        for p in raw
    ]
    meta = TownMeta(**json.loads((path / "meta.json").read_text()))
    return graph, places, meta
