"""Step 2.5: merge places and documents into one knowledge base.

Every item gets the same shape: id, doc_type, text, source, date, language, geometry (+ extras).
Places get a text like
  "Grundschule St. Martin, school (Schule) in Dernau (Dernau). Operator: Kreis Ahrweiler. ..."
Flood information stays in SEPARATE fields, never in the text: in planning scenarios
the system must not read the post-event answer key.

Run:  python src/georag/build_kb.py
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point, shape
from shapely.ops import polygonize
from shapely.strtree import STRtree

from config import EAST, METRIC_CRS, NORTH, SOUTH, WEST
from download_osm import fetch

DATA = Path(__file__).resolve().parents[2] / "data"
ADMIN_CACHE = DATA / "raw" / "osm_settlements_admin.json"
OUT = DATA / "kb" / "knowledge_base.jsonl"
DUPLICATE_M = 50
FLOOD_WORDS = ["hochwasser", "flut", "überschwemm", "2021", "flood"]  # flags post-event text

LABELS = {  # English + German, so both languages match
    "pharmacy": "pharmacy (Apotheke)", "hospital": "hospital (Krankenhaus)",
    "fire_station": "fire station (Feuerwehr)", "school": "school (Schule)",
    "sports_hall": "sports hall (Sporthalle)",
    "community_centre": "community centre (Gemeindezentrum, Bürgerhaus)",
}
_to_m = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)


def to_metric(g):
    return shapely.transform(g, lambda c: np.column_stack(_to_m.transform(c[:, 0], c[:, 1])))


def settlements_and_municipalities():
    """Settlement points and municipality polygons, downloaded once and cached."""
    if not ADMIN_CACHE.exists():
        bbox = f"({SOUTH},{WEST},{NORTH},{EAST})"
        query = (f'[out:json][timeout:180];(node["place"~"^(town|village|hamlet|suburb)$"]{bbox};'
                 f'relation["boundary"="administrative"]["admin_level"="8"]{bbox};);out geom;')
        print("Downloading settlements and municipality boundaries...")
        ADMIN_CACHE.write_text(json.dumps(fetch(query), ensure_ascii=False), encoding="utf-8")
    elements = json.loads(ADMIN_CACHE.read_text(encoding="utf-8"))

    settlements = [(e["tags"]["name"], Point(e["lon"], e["lat"]))
                   for e in elements if e["type"] == "node" and "name" in e.get("tags", {})]
    municipalities = []
    for e in elements:
        if e["type"] == "relation" and "name" in e.get("tags", {}):
            # A boundary relation is a set of border lines: glue them into polygons
            lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                     for m in e.get("members", []) if m["type"] == "way" and m.get("role") in ("outer", "")]
            area = shapely.union_all(list(polygonize(lines)))
            if not area.is_empty:
                municipalities.append((e["tags"]["name"], area))
    print(f"  {len(settlements)} settlements, {len(municipalities)} municipalities")
    return settlements, municipalities


def place_text(p, settlement, municipality):
    label = LABELS[p["category"]]
    what = f"{p['name']}, {label}" if p["name"] else f"A {label}"  # unnamed places get no fake name
    where = settlement if settlement == municipality else f"{settlement} ({municipality})"
    tags = p["tags"]
    parts = [f"{what} in {where}."]
    if tags.get("addr:street"):
        parts.append(f"Address: {tags['addr:street']} {tags.get('addr:housenumber', '')}".strip() + ".")
    for key, text in [("operator", "Operator"), ("opening_hours", "Opening hours"),
                      ("wheelchair", "Wheelchair accessible"), ("building:levels", "Floors")]:
        # NOT the free-text "description": volunteers write things like "damaged by the 2021 flood"
        # into it, which would leak the answer key into planning scenarios. It gets its own field.
        if tags.get(key):
            parts.append(f"{text}: {tags[key]}.")
    return " ".join(parts)


def remove_duplicates(places):
    """Same category and closer than DUPLICATE_M metres -> keep the one with more tags."""
    places = sorted(places, key=lambda f: -len(f["properties"]["tags"]))
    kept, by_cat = [], {}
    for f in places:
        pt = to_metric(Point(f["geometry"]["coordinates"]))
        cat = f["properties"]["category"]
        if any(pt.distance(q) < DUPLICATE_M for q in by_cat.get(cat, [])):
            continue
        by_cat.setdefault(cat, []).append(pt)
        kept.append(f)
    return kept


if __name__ == "__main__":
    settlements, municipalities = settlements_and_municipalities()
    s_tree = STRtree([to_metric(p) for _, p in settlements])

    places = json.loads((DATA / "osm_places_flood.geojson").read_text(encoding="utf-8"))["features"]
    unique = remove_duplicates(places)
    print(f"Places: {len(places)} -> {len(unique)} after removing duplicates")

    OUT.parent.mkdir(exist_ok=True)
    counts = Counter()
    with OUT.open("w", encoding="utf-8") as out:
        for f in unique:
            p, pt = f["properties"], Point(f["geometry"]["coordinates"])
            desc = p["tags"].get("description", "")
            settlement = settlements[s_tree.nearest(to_metric(pt))][0]
            municipality = next((n for n, area in municipalities if area.contains(pt)), settlement)
            item = {"id": p["osm_id"], "doc_type": "place", "text": place_text(p, settlement, municipality),
                    "source": "OpenStreetMap", "date": None, "language": "en+de", "geometry": f["geometry"],
                    "category": p["category"], "settlement": settlement, "municipality": municipality,
                    # flood info: separate fields, used at ranking time, NOT in the text
                    "flood_status": p.get("flood_status"), "dist_to_flood_m": p.get("dist_to_flood_m"),
                    "damage": p.get("damage"),
                    "osm_description": desc,
                    "mentions_flood": any(w in desc.lower() for w in FLOOD_WORDS)}
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            counts["place"] += 1
            counts["(places whose description mentions the flood)"] += item["mentions_flood"]
        for doc_file in sorted((DATA / "docs").glob("*.jsonl")):
            for line in doc_file.read_text(encoding="utf-8").splitlines():
                doc = json.loads(line)
                doc.setdefault("doc_type", doc_file.stem)
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                counts[doc["doc_type"]] += 1

    print(f"\nKnowledge base: {sum(v for k, v in counts.items() if not k.startswith('('))} items -> {OUT.relative_to(DATA.parent)}")
    for k, v in counts.items():
        print(f"  {k:20} {v}")
    print("\nExamples:")
    for line in OUT.read_text(encoding="utf-8").splitlines()[:3]:
        print("  " + json.loads(line)["text"])