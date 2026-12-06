"""Step 5: retrieval and ranking (the Spatial-RAG core).

find_places   -> spatial + category filter in SQL, then rank by distance AND meaning (Pareto)
ask_documents -> date <= as_of (no leakage) + area filter, rank by meaning
count         -> SQL COUNT(*) over all matches (retrieval returns only the top k, so it can't count)

Run:  python src/georag/retrieve.py "Wo ist die nächste Apotheke bei Dernau?"
      python src/georag/retrieve.py "Was soll ich bei Hochwasser tun?" --as-of 2021-07-15
"""
import argparse

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from parse import DB_URL, parse

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K, W_MEANING = 5, 0.6  # final score = 0.6 * meaning + 0.4 * spatial (fixed; the paper's h(I) is unspecified)
FLOOD_MAP_DATE = "2021-07-20"  # last Copernicus EMSR517 product we combine; before this, no flood map existed
NEAR_WATER_M = 50

# Spatial filter for each relation. :ref is the reference geometry (point or area).
SPATIAL = {
    "near": "ST_DWithin(kb.geom, ref.geom, %(radius)s)",
    "in": "ST_Within(kb.geom, ref.geom)",
}


NEAREST_N = 10  # no distance in the question: the 10 nearest are always candidates (10, not 5: flooded ones may be removed later)


def spatial_filter(q):
    """'near' with no distance given: within the default radius OR among the nearest, however far.
    Otherwise 'the nearest hospital' could never be found when it is 13 km away."""
    if q.relation == "near" and not q.radius_given:
        return (f"({SPATIAL['near']} OR kb.id IN (SELECT k.id FROM kb k WHERE k.doc_type = 'place' "
                f"AND k.category = ANY(%(cats)s) ORDER BY k.geom <-> ref.geom LIMIT {NEAREST_N}))")
    return SPATIAL[q.relation]


def ref_join(q):
    """SQL to fetch the reference geometry, or nothing if the question names no place."""
    return ("CROSS JOIN (SELECT geom FROM ref_places WHERE name = %(ref)s AND kind = %(kind)s LIMIT 1) ref"
            if q.resolved else "")


def find_places(q, conn, qvec, as_of, flood_aware):
    where = "kb.doc_type = 'place' AND kb.category = ANY(%(cats)s)"
    if q.resolved:
        where += " AND " + spatial_filter(q)
    rows = conn.execute(f"""
        SELECT kb.id, kb.text, {"ST_Distance(kb.geom, ref.geom)" if q.resolved else "NULL"},
               1 - (kb.embedding <=> %(v)s), kb.flood_status, kb.dist_to_flood_m, kb.damage
        FROM kb {ref_join(q)} WHERE {where}
        ORDER BY kb.embedding <=> %(v)s LIMIT 200""", params(q, qvec)).fetchall()
    cands = [dict(id=i, text=t, metres=d, meaning=s, flood=flood_label(f, w, dmg, as_of))
             for i, t, d, s, f, w, dmg in rows]
    if not flood_aware:  # the Spatial-RAG baseline: flood information is ignored
        return rank(cands)
    # Step 7 (our extension): never recommend a place that was in the flood area
    flooded = [c for c in rank(cands) if c["flood"] == "flooded"]  # would have been in the baseline top 5
    if flooded:  # tell the LLM what was removed, so it can explain it
        names = "; ".join(short_name(c["text"]) for c in flooded)
        q.warnings.append(f"excluded because they lay inside the observed flood area: {names}")
    return rank([c for c in cands if c["flood"] != "flooded"])


def short_name(text):
    """'Ahrtalschule, school ...' -> 'Ahrtalschule'; unnamed 'A school (Schule) in X. ...' -> 'A school (Schule) in X'."""
    return text.split(".")[0] if text.startswith("A ") else text.split(",")[0]


def flood_label(status, dist_to_water, damage, as_of):
    """Flood situation of a place, using only flood maps that existed at as_of (no leakage)."""
    if as_of < FLOOD_MAP_DATE:
        return "unknown (no flood map available yet)"
    if status == "flooded":
        return "flooded"
    if status == "dry" and (damage or (dist_to_water is not None and dist_to_water <= NEAR_WATER_M)):
        return "uncertain (dry on the map, but close to water or near damaged buildings)"
    return "dry" if status == "dry" else "unknown (area not mapped)"


def rank(cands):
    """Spatial-RAG ranking: spatial score 1/(1 + km); keep the Pareto front first, then weighted score."""
    for c in cands:
        c["spatial"] = 1.0 if c["metres"] is None else 1 / (1 + c["metres"] / 1000)
        c["score"] = W_MEANING * c["meaning"] + (1 - W_MEANING) * c["spatial"]
    for c in cands:  # Pareto: no other candidate is at least as good on both and better on one
        c["pareto"] = not any(o["spatial"] >= c["spatial"] and o["meaning"] >= c["meaning"]
                              and (o["spatial"], o["meaning"]) != (c["spatial"], c["meaning"]) for o in cands)
    return sorted(cands, key=lambda c: (not c["pareto"], -c["score"]))[:TOP_K]


def ask_documents(q, conn, qvec, as_of):
    where = "kb.doc_type <> 'place' AND kb.date <= %(as_of)s"  # leakage rule: nothing from after as_of
    if q.resolved:  # documents about that area, plus general advice that applies everywhere
        where += " AND (kb.geom IS NULL OR ST_Intersects(kb.geom, ref.geom))"
    rows = conn.execute(f"""
        SELECT kb.id, kb.text, 1 - (kb.embedding <=> %(v)s) FROM kb {ref_join(q)}
        WHERE {where} ORDER BY kb.embedding <=> %(v)s LIMIT {TOP_K}""",
        params(q, qvec) | {"as_of": as_of}).fetchall()
    return [dict(id=i, text=t, meaning=s) for i, t, s in rows]


def count(q, conn):
    where = "kb.doc_type = 'place' AND kb.category = ANY(%(cats)s)"
    if q.resolved:
        where += " AND " + SPATIAL[q.relation]
    n = conn.execute(f"SELECT count(*) FROM kb {ref_join(q)} WHERE {where}", params(q, None)).fetchone()[0]
    area = (f"inside {q.resolved}" if q.relation == "in" else f"within {q.radius_m / 1000:.0f} km of {q.resolved}"
            ) if q.resolved else "in the whole study area"
    return [dict(id="count", count=n,
                 text=f"Exact count from the OpenStreetMap database: {n} places of type {', '.join(q.categories)} {area}.")]


def params(q, qvec):
    return {"cats": q.categories, "ref": q.resolved, "kind": q.resolved_kind, "radius": q.radius_m, "v": qvec}


def retrieve(question, conn, model, as_of="9999", flood_aware=True):
    q = parse(question, conn)
    if q.question_type == "count":
        return q, count(q, conn)
    qvec = np.asarray(model.encode(question, normalize_embeddings=True))
    if q.question_type == "ask_documents":
        return q, ask_documents(q, conn, qvec, as_of)
    return q, find_places(q, conn, qvec, as_of, flood_aware)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--as-of", default="9999", help="simulated date, e.g. 2021-07-15 (default: no limit)")
    ap.add_argument("--no-flood", action="store_true", help="baseline: ignore flood information")
    a = ap.parse_args()
    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        q, results = retrieve(a.question, conn, SentenceTransformer(MODEL), a.as_of, not a.no_flood)
    where = f"{q.relation} {q.resolved} ({q.resolved_kind})" if q.resolved else "no place"
    print(f"{q.question_type} | {q.categories} | {where} | radius {q.radius_m} m | as_of {a.as_of}")
    for w in q.warnings:
        print(f"  ! {w}")
    for r in results:
        dist = f"{r['metres']:6.0f} m" if r.get("metres") is not None else ""
        flag = "*" if r.get("pareto") else " "
        flood = f"  [{r['flood'].split(' (')[0]}]" if r.get("flood") else ""
        print(f" {flag} {r.get('meaning', 0):.2f} {dist}{flood}  {r['text'][:85]}")
