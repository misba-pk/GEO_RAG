"""Step 8.1: build the template part of the test set (QA set).

Every gold answer is computed here with plain geometry (ST_Distance), NOT with our
retrieval pipeline, so the test is not circular.

Run:  python src/georag/make_qa.py   ->  data/eval/qa_template.jsonl
"""
import json
import random
from pathlib import Path

import psycopg

from parse import DB_URL
from retrieve import short_name

OUT = Path(__file__).resolve().parents[2] / "data" / "eval" / "qa_template.jsonl"
SEED, PER_TEMPLATE, DEV_SHARE, GOLD_K = 42, 15, 0.3, 10
EXCLUDE = {"Dernau", "Mayschoß", "Bad Neuenahr-Ahrweiler"}  # in prompt/app examples: we tuned on them

NEAREST = {  # category -> (German, English) wording
    "pharmacy": ("eine Apotheke", "pharmacy"),
    "hospital": ("ein Krankenhaus", "hospital"),
    "fire_station": ("die Feuerwehr", "fire station"),
    "school": ("eine Schule", "school"),
}
SHELTER = ["school", "sports_hall", "community_centre"]

GOLD_SQL = """
SELECT kb.id, kb.text, ST_Distance(kb.geom, r.geom)
FROM kb, (SELECT geom FROM ref_places WHERE name = %(place)s AND kind = 'settlement') r
WHERE kb.doc_type = 'place' AND kb.category = ANY(%(cats)s)
  AND (NOT %(safe)s OR kb.flood_status IS DISTINCT FROM 'flooded')
ORDER BY ST_Distance(kb.geom, r.geom) LIMIT %(k)s"""

VALLEY_SQL = """
SELECT DISTINCT r.name FROM ref_places r
JOIN kb ON kb.doc_type = 'place' AND kb.flood_status = 'flooded' AND kb.category = ANY(%s)
       AND ST_DWithin(kb.geom, r.geom, 5000)
WHERE r.kind = 'settlement'"""


def gold(conn, place, cats, safe=False):
    """The true nearest places, closest first (no search radius: the real answer, wherever it is)."""
    rows = conn.execute(GOLD_SQL, dict(place=place, cats=cats, safe=safe, k=GOLD_K)).fetchall()
    return dict(gold_ids=[i for i, _, _ in rows], gold_names=[short_name(t) for _, t, _ in rows],
                gold_m=[round(m) for _, _, m in rows])


if __name__ == "__main__":
    rng = random.Random(SEED)
    with psycopg.connect(DB_URL) as conn:
        # Only unique settlement names: with two "Kesseling"s the gold answer would be ambiguous
        names = sorted(n for (n,) in conn.execute(
            "SELECT name FROM ref_places WHERE kind = 'settlement' GROUP BY name HAVING count(*) = 1")
            if n not in EXCLUDE)
        rng.shuffle(names)
        dev = set(names[:int(len(names) * DEV_SHARE)])  # split by village: none is in both dev and test

        rows = []
        for cat, (de, en) in NEAREST.items():
            for place in rng.sample(names, PER_TEMPLATE):
                lang = rng.choice(["de", "en"])
                text = (f"Wo finde ich {de} in der Nähe von {place}?" if lang == "de"
                        else f"Where is the closest {en} to {place}?")
                # after the flood, a flooded pharmacy is no answer: it is closed or unreachable
                rows.append(dict(type="nearest", question=text, language=lang, place=place,
                                 categories=[cat], **gold(conn, place, [cat], safe=True)))
        # Safety questions only make sense where something flooded nearby: villages in the valley
        valley = sorted(n for (n,) in conn.execute(VALLEY_SQL, [SHELTER]) if n in names)
        for place in rng.sample(valley, min(len(valley), 2 * PER_TEMPLATE)):
            lang = rng.choice(["de", "en"])
            text = (f"Wo gibt es eine Notunterkunft in der Nähe von {place}?" if lang == "de"
                    else f"Where can I find an emergency shelter near {place}?")
            rows.append(dict(type="nearest_safe", question=text, language=lang, place=place,
                             categories=SHELTER, **gold(conn, place, SHELTER, safe=True)))

    rows = [dict(qid=f"t{i:03d}", split="dev" if r["place"] in dev else "test", as_of="9999", **r)
            for i, r in enumerate(rows)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    far = sum(r["gold_m"][0] > 5000 for r in rows if r["gold_m"])
    print(f"{len(rows)} questions -> {OUT}")
    print(f"  dev {sum(r['split'] == 'dev' for r in rows)} | test {sum(r['split'] == 'test' for r in rows)}")
    print(f"  {len(valley)} valley villages have a flooded shelter-type place within 5 km")
    print(f"  {far} questions: the true nearest place is more than 5 km away (outside our search radius)")
    for r in rows[::20]:
        print(f"  {r['qid']} [{r['split']}] {r['question']}  ->  {r['gold_names'][0]} ({r['gold_m'][0]} m)")
