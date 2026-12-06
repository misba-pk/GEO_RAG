"""Step 4: turn a natural-language question into a checked, geocoded query form.

    "Wo ist die nächste Apotheke in Dernau?"
      -> LLM fills a small form   {question_type, target, reference, relation, radius_m}
      -> our code validates it    (never trust LLM output blindly)
      -> our code geocodes it     ("Dernau" -> geometry, from OUR settlements table, never from the LLM)

Following Spatial-RAG, the LLM only parses step by step; our code builds the query.

Run:  python src/georag/parse.py "Gibt es eine Notunterkunft bei Mayschoß?"
      python src/georag/parse.py --demo
"""
import difflib
import json
import os
import sys
from dataclasses import dataclass, field

import psycopg

from llm import chat

DB_URL = os.getenv("GEORAG_DB_URL", "postgresql://georag:georag@localhost:5433/georag")
DEFAULT_RADIUS_M = 5000  # paper uses ~1 km for "nearby" in a city; the rural Ahr valley needs more

CATEGORIES = ["pharmacy", "hospital", "fire_station", "school", "sports_hall", "community_centre"]
TARGETS = {**{c: [c] for c in CATEGORIES},
           "shelter": ["school", "sports_hall", "community_centre"],  # what people actually ask for
           "any": CATEGORIES}

PROMPT = """You turn a question about places in the Ahr valley (Germany) into a JSON form.
The question can be German or English. Fill in ONLY these fields:

"question_type": "find_places" (looking for a place) | "count" (how many / wie viele / number of places)
                 | "ask_documents" (advice, facts, damage numbers) | "unknown"
"target": one of {targets}
"reference": the place name from the question, copied exactly (e.g. "Dernau"), or null
"relation": "near" (close to / bei / in der Nähe / nächste) | "in" (inside a town / in)
"radius_m": a number only if the question gives a distance (e.g. "within 2 km" -> 2000), else null
"language": "de" if the question is German, "en" if English

Rules: never invent coordinates or places. "Notunterkunft", "Unterkunft", "shelter" -> "shelter".
"Krankenhaus", "Klinik" -> "hospital". "Apotheke", "Medikamente" -> "pharmacy". "Feuerwehr" -> "fire_station".

Examples:
Q: Wo ist die nächste Apotheke bei Dernau?
A: {{"question_type": "find_places", "target": "pharmacy", "reference": "Dernau", "relation": "near", "radius_m": null}}
Q: Which schools are in Bad Neuenahr-Ahrweiler?
A: {{"question_type": "find_places", "target": "school", "reference": "Bad Neuenahr-Ahrweiler", "relation": "in", "radius_m": null}}
Q: Was soll ich während eines Hochwassers tun?
A: {{"question_type": "ask_documents", "target": "any", "reference": null, "relation": "near", "radius_m": null}}

Q: {question}
A:"""


@dataclass
class ParsedQuery:
    question: str
    question_type: str = "unknown"
    target: str = "any"
    categories: list = field(default_factory=lambda: list(CATEGORIES))
    reference: str | None = None          # as written in the question
    resolved: str | None = None           # as found in our table
    resolved_kind: str | None = None      # settlement | municipality
    relation: str = "near"
    radius_m: int = DEFAULT_RADIUS_M
    radius_given: bool = False            # did the user name a distance ("within 2 km")?
    language: str = "de"
    warnings: list = field(default_factory=list)


def validate(question: str, raw: str) -> ParsedQuery:
    """Check every field of the LLM's form; replace anything invalid with a safe default."""
    q = ParsedQuery(question)
    try:
        form = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        q.warnings.append("LLM did not return valid JSON; using defaults")
        return q
    if form.get("question_type") in ("find_places", "count", "ask_documents", "unknown"):
        q.question_type = form["question_type"]
    if form.get("target") in TARGETS:
        q.target = form["target"]
    elif form.get("target"):
        q.warnings.append(f"unknown target {form['target']!r}; searching all categories")
    q.categories = TARGETS[q.target]
    if form.get("relation") in ("near", "in"):
        q.relation = form["relation"]
    if form.get("language") in ("de", "en"):
        q.language = form["language"]
    radius = form.get("radius_m")
    if radius is not None and not any(ch.isdigit() for ch in question):  # e.g. copied "2000" from the prompt
        q.warnings.append(f"ignored radius {radius!r}: the question names no distance")
    elif isinstance(radius, (int, float)) and 50 <= radius <= 50_000:
        q.radius_m, q.radius_given = int(radius), True
    elif radius is not None:
        q.warnings.append(f"ignored implausible radius {radius!r}")
    ref = form.get("reference")
    if isinstance(ref, str) and ref.strip():
        if ref.strip().lower() in question.lower():  # the name must really be IN the question
            q.reference = ref.strip()
        else:
            q.warnings.append(f"LLM reference {ref!r} is not in the question; ignored")
    return q


def geocode(q: ParsedQuery, conn) -> ParsedQuery:
    """Find the reference name in our own settlements/municipalities table (exact, then fuzzy)."""
    if not q.reference:
        # Safety net: the LLM missed or invented the place -> look for a known name in the question
        known = sorted({n for (n,) in conn.execute("SELECT name FROM ref_places")}, key=len, reverse=True)
        found = next((n for n in known if n.lower() in q.question.lower()), None)
        if not found:
            return q
        q.reference = found
        q.warnings.append(f"place {found!r} found in the question text (LLM missed it)")
    # Areas for "in", counts and documents; points for "near". Our own places (poi) come last.
    wants_area = q.relation == "in" or q.question_type in ("count", "ask_documents")
    order = ["municipality", "settlement", "poi"] if wants_area else ["settlement", "municipality", "poi"]
    rows = conn.execute("SELECT name, kind FROM ref_places").fetchall()
    for kind in order:
        names = [n for n, k in rows if k == kind]
        exact = [n for n in names if n.lower() == q.reference.lower()]
        if len(exact) > 1:
            q.warnings.append(f"{q.reference!r} is ambiguous: {len(exact)} {kind}s share this name; using one")
        close = exact or difflib.get_close_matches(q.reference, names, n=1, cutoff=0.8)  # Mayschoss ~ Mayschoß
        if close:
            q.resolved, q.resolved_kind = close[0], kind
            if not exact:
                q.warnings.append(f"{q.reference!r} matched to {close[0]!r} (fuzzy)")
            return q
    q.warnings.append(f"place {q.reference!r} not found in the study area")
    return q


def parse(question: str, conn) -> ParsedQuery:
    raw = chat(PROMPT.format(targets=" | ".join(TARGETS), question=question), json_mode=True)
    return geocode(validate(question, raw), conn)


DEMO_QUESTIONS = [
    "Wo ist die nächste Apotheke bei Dernau?",
    "Gibt es eine Notunterkunft in der Nähe von Mayschoss?",
    "Which hospitals are in Bad Neuenahr-Ahrweiler?",
    "Fire stations within 3 km of Altenahr",
    "Was soll ich während eines Hochwassers tun?",
    "How many homes were destroyed in Bad Neuenahr-Ahrweiler?",
    "Where can I get insulin near Heimersheim?",
    "Wo finde ich eine Schule in Berlin?",  # tricky: Berlin is outside the study area
]

if __name__ == "__main__":
    questions = DEMO_QUESTIONS if "--demo" in sys.argv or len(sys.argv) < 2 else [" ".join(sys.argv[1:])]
    with psycopg.connect(DB_URL) as conn:
        for question in questions:
            q = parse(question, conn)
            where = f"{q.resolved} ({q.resolved_kind})" if q.resolved else "-"
            print(f"\n{question}\n  {q.question_type} | {q.target} -> {q.categories}\n"
                  f"  {q.relation} {where} | radius {q.radius_m} m")
            for w in q.warnings:
                print(f"  ! {w}")
