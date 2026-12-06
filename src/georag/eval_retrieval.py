"""Step 8.2: score retrieval against the QA set (answers are not generated yet).

Run:  python src/georag/eval_retrieval.py              (dev split, flood-aware)
      python src/georag/eval_retrieval.py --no-flood   (Spatial-RAG baseline)
"""
import argparse
import csv
import json
import math
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from parse import DB_URL
import retrieve as ret
from retrieve import MODEL, retrieve

EVAL = Path(__file__).resolve().parents[2] / "data" / "eval"
K = 5


def scores(item, q, results):
    got, gold = [r["id"] for r in results], item["gold_ids"]
    rel = {g: len(gold) - i for i, g in enumerate(gold)}  # the nearest place counts most
    dcg = sum(rel.get(g, 0) / math.log2(i + 2) for i, g in enumerate(got[:K]))
    ideal = sum(rel[g] / math.log2(i + 2) for i, g in enumerate(gold[:K]))
    return dict(
        parse_ok=(q.resolved == item["place"] and set(q.categories) == set(item["categories"])
                  and q.relation == "near" and not q.radius_given),  # no template question gives a distance
        hit1=bool(got) and got[0] == gold[0],                       # true nearest ranked first?
        recall5=len(set(got[:K]) & set(gold[:K])) / min(K, len(gold)),  # how many of the 5 nearest found
        ndcg5=dcg / ideal,                                          # are the nearest ones near the top?
        flooded5=sum(r.get("flood") == "flooded" for r in results[:K]),  # unsafe places shown
    )


def mean(group, key):
    return sum(r[key] for r in group) / len(group)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", help="dev while tuning; test only once at the end")
    ap.add_argument("--no-flood", action="store_true", help="baseline: ignore flood information")
    ap.add_argument("--w-meaning", type=float, help="override the ranking weight (default 0.6)")
    a = ap.parse_args()
    if a.w_meaning is not None:
        ret.W_MEANING = a.w_meaning
    items = [json.loads(line) for line in (EVAL / "qa_template.jsonl").read_text(encoding="utf-8").splitlines()]
    items = [it for it in items if it["split"] == a.split]

    model, rows = SentenceTransformer(MODEL), []
    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        for it in items:
            q, results = retrieve(it["question"], conn, model, it["as_of"], not a.no_flood)
            rows.append(dict(qid=it["qid"], type=it["type"], question=it["question"], resolved=q.resolved,
                             categories=" ".join(q.categories), **scores(it, q, results)))
            print(f"  {it['qid']}  parse_ok={rows[-1]['parse_ok']:d}  hit@1={rows[-1]['hit1']:d}  {it['question']}")

    mode = ("baseline" if a.no_flood else "flood_aware") + f"_w{ret.W_MEANING}"
    out = EVAL / f"retrieval_{a.split}_{mode}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{mode}, {a.split} split  ->  {out.name}")
    print(f"{'type':<13} {'n':>3} {'parse_ok':>9} {'hit@1':>6} {'recall@5':>9} {'ndcg@5':>7} {'flooded@5':>10}")
    for t in sorted({r["type"] for r in rows}):
        g = [r for r in rows if r["type"] == t]
        print(f"{t:<13} {len(g):>3} {mean(g, 'parse_ok'):>9.2f} {mean(g, 'hit1'):>6.2f} "
              f"{mean(g, 'recall5'):>9.2f} {mean(g, 'ndcg5'):>7.2f} {mean(g, 'flooded5'):>10.2f}")
