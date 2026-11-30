"""Step 2.2b: download places in our study area from OpenStreetMap (Overpass API).

Run:  python src/georag/download_osm.py
"""
import json
import time
from collections import Counter
from pathlib import Path

import requests

from config import EAST, NORTH, SOUTH, WEST

OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "osm_places.geojson"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Our category -> the OSM tag that marks it. (amenity=shelter is mostly bus stops,
# so schools, sports halls and community centres are our shelter candidates.)
CATEGORIES = {
    "pharmacy":         ("amenity", "pharmacy"),
    "hospital":         ("amenity", "hospital"),
    "fire_station":     ("amenity", "fire_station"),
    "school":           ("amenity", "school"),
    "sports_hall":      ("leisure", "sports_hall"),
    "community_centre": ("amenity", "community_centre"),
}


def build_query():
    bbox = f"({SOUTH},{WEST},{NORTH},{EAST})"  # Overpass order: south, west, north, east
    lines = "".join(f'nwr["{k}"="{v}"]{bbox};' for k, v in CATEGORIES.values())
    return f"[out:json][timeout:120];({lines});out center;"


def fetch(query, retries=3):
    for attempt in range(1, retries + 1):
        r = requests.post(OVERPASS_URL, data={"data": query}, timeout=180,
                          headers={"User-Agent": "GeoRAG student project (TU Berlin)"})
        if r.ok:
            return r.json()["elements"]
        print(f"Overpass busy ({r.status_code}), retry {attempt}/{retries}...")
        time.sleep(15 * attempt)
    raise RuntimeError("Overpass did not answer. Try again in a few minutes.")


def to_feature(el):
    """One OSM object -> one GeoJSON point, or None if it is not one of our categories."""
    tags = el.get("tags", {})
    category = next((c for c, (k, v) in CATEGORIES.items() if tags.get(k) == v), None)
    point = el if "lat" in el else el.get("center")  # ways/relations only have a center
    if category is None or point is None:
        return None
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [point["lon"], point["lat"]]},  # lon first!
        "properties": {"osm_id": f"{el['type']}/{el['id']}", "category": category,
                       "name": tags.get("name", ""), "tags": tags},
    }


if __name__ == "__main__":
    print("Downloading from Overpass (can take a minute)...")
    features = [f for f in map(to_feature, fetch(build_query())) if f]

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    counts = Counter(f["properties"]["category"] for f in features)
    print(f"Saved {len(features)} places to {OUT_PATH.name}")
    for c in CATEGORIES:
        print(f"  {c:17} {counts[c]}")
    print(f"  (without a name: {sum(not f['properties']['name'] for f in features)})")