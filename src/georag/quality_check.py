""" make a checklist to measure how correct the OSM places are.

Picks ALL hospitals plus a random sample of other places (fixed seed = same sample every run)
and writes data/quality_check.csv. Fill in the empty columns by hand, using an independent
source (official website, Google Maps / Street View, operator's page), then run with --score.

Run:  python src/georag/quality_sample.py           # make the checklist
      python src/georag/quality_sample.py --score   # after filling it in
"""
import csv
import json
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
KB = DATA / "kb" / "knowledge_base.jsonl"
CHECKLIST = DATA / "quality_check.csv"
SAMPLE_SIZE, SEED = 30, 42
FILL_IN = ["exists (y/n)", "category correct (y/n)", "name correct (y/n)", "checked with", "notes"]


def make_checklist():
    places = [d for d in map(json.loads, KB.read_text(encoding="utf-8").splitlines()) if d["doc_type"] == "place"]
    hospitals = [p for p in places if p["category"] == "hospital"]
    others = random.Random(SEED).sample([p for p in places if p["category"] != "hospital"], SAMPLE_SIZE)
    with CHECKLIST.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["osm_id", "category", "text", "osm_link", "maps_link"] + FILL_IN)
        for p in hospitals + others:
            lon, lat = p["geometry"]["coordinates"]
            w.writerow([p["id"], p["category"], p["text"],
                        f"https://www.openstreetmap.org/{p['id']}",
                        f"https://www.google.com/maps?q={lat},{lon}"] + [""] * len(FILL_IN))
    print(f"Checklist with {len(hospitals)} hospitals + {SAMPLE_SIZE} random places -> {CHECKLIST.name}")


def score():
    rows = list(csv.DictReader(CHECKLIST.open(encoding="utf-8")))
    done = [r for r in rows if r["exists (y/n)"].strip()]
    print(f"Checked {len(done)} of {len(rows)} places")
    for col in FILL_IN[:3]:
        answers = [r[col].strip().lower() for r in done if r[col].strip()]
        if answers:
            ok = answers.count("y")
            print(f"  {col:24} {ok}/{len(answers)} = {100 * ok / len(answers):.0f}% correct")


if __name__ == "__main__":
    score() if "--score" in sys.argv else make_checklist()