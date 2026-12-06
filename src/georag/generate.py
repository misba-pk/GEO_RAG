"""Step 6: write the final answer from the retrieved results, with numbered sources.

Run:  python src/georag/generate.py "Wo ist die nächste Apotheke bei Dernau?" [--as-of 2021-07-15]
"""
import argparse

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from llm import chat
from parse import DB_URL
from retrieve import MODEL, retrieve, short_name

PROMPT = """You are an assistant for flood emergencies in the Ahr valley, Germany.
{today}Answer the question using ONLY the numbered sources below. Rules:
- Answer in {language}, in 2-4 short sentences.
- Cite sources like [1]. Mention distances in km when given.
- If the sources do not answer the question, say so honestly. Never guess.
- Never claim that something does not exist. Only say what the sources show (e.g. "the nearest one I found is ...").
- If a source has a flood status, mention it. Warn clearly about "uncertain" or "unknown" status.
{search}{notes}
SOURCES:
{sources}

QUESTION: {question}
ANSWER:"""


def build_prompt(question, q, results, as_of, flood_aware=True):
    sources = "\n".join(
        f"[{i}] {r['text']}"
        + (f" (distance: {r['metres'] / 1000:.1f} km)" if r.get("metres") is not None else "")
        # the baseline must not see flood information at all, or the comparison is unfair
        + (f" (flood status: {r['flood']})" if r.get("flood") and flood_aware else "")
        for i, r in enumerate(results, 1)) or "(no sources found)"
    today = f"Today is {as_of}. You know nothing that happened after this date.\n" if as_of != "9999" else ""
    notes = "".join(f"- Note: {w}. Tell the user if this matters.\n" for w in q.warnings)
    # Tell the LLM HOW the sources were found, otherwise it cannot know that "3.7 km" means "from Dernau"
    search = ""
    if q.resolved and q.question_type == "find_places":
        area = "inside" if q.relation == "in" else (f"within {q.radius_m / 1000:.0f} km of" if q.radius_given else "near")
        search = (f"- The sources are the best matches {area} {q.resolved}, best first. "
                  f"Distances are measured from {q.resolved}. The nearest one answers 'nearest' questions.\n")
    if q.question_type == "count":
        search += ("- The source is an exact count of ALL matching places in the database, not a sample. "
                   "Give this number as the answer, and add that it is based on OpenStreetMap, which may be incomplete.\n")
    if q.target == "shelter":  # our data has no official shelters, only buildings that could serve as one
        search += ("- These are only POSSIBLE shelter locations (schools, sports halls, community centres), "
                   "not confirmed official shelters. Say this clearly.\n")
    search += facts(results, flood_aware)
    language = "German" if q.language == "de" else "English"
    return PROMPT.format(today=today, search=search, notes=notes, sources=sources,
                         question=question, language=language)


def facts(results, flood_aware):
    """Exact facts computed in code, so a small LLM only has to phrase them, not reason about them."""
    places = [(i, r) for i, r in enumerate(results, 1) if r.get("metres") is not None]
    if not places:
        return ""
    name = lambda i, r: f"[{i}] {short_name(r['text'])}, {r['metres'] / 1000:.1f} km"
    lines = ["FACTS (computed exactly by the system; base your answer on them):",
             "- Places WERE found, so never say that none exist.",
             "- Nearest place found: " + name(*min(places, key=lambda p: p[1]["metres"]))]
    dry = [p for p in places if p[1].get("flood") == "dry"]
    if flood_aware and dry:
        lines.append('- Nearest place with flood status "dry": ' + name(*min(dry, key=lambda p: p[1]["metres"])))
    return "\n".join(lines) + "\n"


def answer(question, conn, model, as_of="9999", flood_aware=True):
    q, results = retrieve(question, conn, model, as_of, flood_aware)
    return q, results, chat(build_prompt(question, q, results, as_of, flood_aware))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--as-of", default="9999")
    a = ap.parse_args()
    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        q, results, text = answer(a.question, conn, SentenceTransformer(MODEL), a.as_of)
    print(text, "\n\nSources:")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] {r['text'][:100]}")
