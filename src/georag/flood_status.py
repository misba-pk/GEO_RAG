"""describe each OSM place's flood situation using Copernicus EMSR517.

For every place we add three fields:
    flood_status     flooded | dry | unknown  (unknown = outside every mapped area; NOT dry)
    dist_to_flood_m  metres to the nearest observed water (None if unknown)
    damage           worst Copernicus damage grade of buildings within DAMAGE_RADIUS_M
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

from config import METRIC_CRS

DATA = Path(__file__).resolve().parents[2] / "data"
EMS_DIR = DATA / "raw" / "emsr517"
PLACES_IN = DATA / "osm_places.geojson"
PLACES_OUT = DATA / "osm_places_flood.geojson"

DAMAGE_RADIUS_M = 20
SEVERITY = {"Destroyed": 3, "Damaged": 2, "Possibly damaged": 1}  # higher = worse

_to_metric = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)


def to_metric(geom):
    """Degrees -> metres, so distances come out in metres."""
    return shapely.transform(geom, lambda c: np.column_stack(_to_metric.transform(c[:, 0], c[:, 1])))


def load_features(layer):
    """All features of one layer (e.g. 'observedEventA') from every Copernicus folder."""
    files = sorted(EMS_DIR.glob(f"*/*_{layer}_*.json"))
    if not files:
        raise FileNotFoundError(f"No '{layer}' .json files found in {EMS_DIR}")
    feats = [f for path in files for f in json.loads(path.read_text(encoding="utf-8"))["features"]]
    print(f"  {layer}: {len(feats)} features from {len(files)} files")
    return feats


def load_union(layer):
    geoms = [shapely.make_valid(shape(f["geometry"])) for f in load_features(layer)]
    merged = shapely.union_all(geoms)
    minx, miny, _, _ = merged.bounds  # guard against the lon/lat trap
    assert 5 < minx < 9 and 49 < miny < 52, f"{layer}: coordinates look wrong {merged.bounds}"
    return to_metric(merged)


def load_damage():
    """Damaged building points in metres, plus their severity."""
    points, grades = [], []
    for f in load_features("builtUpP"):
        props = f["properties"]
        grade = props.get("damage_grade") or props.get("damage_gra")  # .json vs .shp names
        if grade in SEVERITY:
            points.append(to_metric(shape(f["geometry"])))
            grades.append(grade)
    return STRtree(points), grades


def describe(pt, flood, mapped, tree, grades):
    if mapped.contains(pt) or flood.contains(pt):
        status = "flooded" if flood.contains(pt) else "dry"
        dist = round(pt.distance(flood), 1)
    else:
        status, dist = "unknown", None
    nearby = [grades[i] for i in tree.query(pt.buffer(DAMAGE_RADIUS_M), predicate="intersects")]
    damage = max(nearby, key=SEVERITY.get) if nearby else None
    return status, dist, damage


if __name__ == "__main__":
    print("Loading Copernicus layers...")
    flood, mapped = load_union("observedEventA"), load_union("areaOfInterestA")
    tree, grades = load_damage()

    places = json.loads(PLACES_IN.read_text(encoding="utf-8"))
    for f in places["features"]:
        p = f["properties"]
        pt = to_metric(Point(f["geometry"]["coordinates"]))
        p["flood_status"], p["dist_to_flood_m"], p["damage"] = describe(pt, flood, mapped, tree, grades)

    PLACES_OUT.write_text(json.dumps(places, ensure_ascii=False, indent=1), encoding="utf-8")

    props = [f["properties"] for f in places["features"]]
    print("\nFlood status:", dict(Counter(p["flood_status"] for p in props)))
    dry = [p for p in props if p["flood_status"] == "dry"]
    print(f"Dry places within 50 m of water: {sum(p['dist_to_flood_m'] <= 50 for p in dry)} of {len(dry)}")
    print(f"Dry places with a damaged building nearby: {sum(p['damage'] is not None for p in dry)}")
    print("Damage at flooded places:",
          dict(Counter(p["damage"] for p in props if p["flood_status"] == "flooded")))
    print(f"\nSaved to {PLACES_OUT.name}")