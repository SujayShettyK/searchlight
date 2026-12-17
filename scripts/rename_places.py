"""Give every business in an already-fetched town a unique made-up name (the original
generator reused about 270 names across 3,720 places). Ids, locations and categories
are unchanged, so evaluation results are unaffected.

    uv run python scripts/rename_places.py data/towns/sf_big data/towns/sf_mission
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from searchlight.geo.osm import fictional_names, town_seed

for d in map(Path, sys.argv[1:]):
    path = d / "places.json"
    places = json.loads(path.read_text())
    names = fictional_names([p["category"] for p in places], town_seed(d.name))
    for p, n in zip(places, names, strict=True):
        p["name"] = n
    path.write_text(json.dumps(places, indent=1))
    print(f"{d.name}: {len(places)} places, {len(set(names))} unique names")
