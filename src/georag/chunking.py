"""Step 2.4d: cut the BBK flood guidance flyers into section chunks for RAG.

Each chunk = one section (e.g. "Verhalten während des Hochwassers") with a context header:
  "BBK Empfehlungen bei Hochwasser (2015) › Verhalten während des Hochwassers:
   • Schalten Sie frühzeitig ... ab.
   • ..."

Run:  python src/georag/chunk_guidance.py
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader

DATA = Path(__file__).resolve().parents[2] / "data"
PDF_DIR = DATA / "raw" / "guidance"
OUT = DATA / "docs" / "guidance.jsonl"

# One entry per flyer. The date decides which scenarios may use it (leakage rule).
FLYERS = [
    {"file": "Empfehlung_Hochwasser.pdf", "title": "BBK Empfehlungen bei Hochwasser", "date": "2015"},
    {"file": "bbk-flyer-hochwasser.pdf", "title": "BBK Empfehlungen bei Hochwasser", "date": "2023-01"},
]

HEADINGS = [
    "Wie entsteht Hochwasser?", "Mögliche Gefahren", "Bin ich betroffen?", "Vorbeugende Maßnahmen:",
    "Verhalten vor dem Hochwasser:", "Verhalten während des Hochwassers:", "Verhalten nach dem Hochwasser:",
]
# Text after these markers is address, logos or photo credits, not advice
BOILERPLATE = ["Empfehlungen bei", "Für weitere Informationen", "Das Bundesamt", "©", "Bildnachweis"]


def clean(text):
    """Repair what PDF extraction breaks: words split across lines, extra spaces."""
    # "Hochwas -\nser" -> "Hochwasser", but keep "Heizöl-\nund Gastanks" (a real hyphen before 'und')
    text = re.sub(r"(\w) ?-\s*\n\s*(?!und\b|oder\b|bzw\b)([a-zäöüß])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def sections(text):
    """Split the flyer text at the known headings (in whatever order they appear in the PDF)."""
    hits = sorted((text.find(h), h) for h in HEADINGS if h in text)
    for (start, heading), (end, _) in zip(hits, hits[1:] + [(len(text), "")]):
        body = " ".join(text[start + len(heading):end].split())  # so "Empfehlungen\nbei" matches too
        cut = min([body.find(m) for m in BOILERPLATE if m in body], default=len(body))
        body = body[:cut]
        # One line per bullet point
        bullets = [" ".join(b.split()) for b in body.split("•")]
        body = "\n".join(("• " + b) if i else b for i, b in enumerate(bullets) if b).strip()
        yield heading.rstrip(":"), body


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as out:
        for flyer in FLYERS:
            pdf = PDF_DIR / flyer["file"]
            text = clean("\n".join(page.extract_text() for page in PdfReader(pdf).pages))
            for heading, body in sections(text):
                header = f"{flyer['title']} ({flyer['date'][:4]}) › {heading}:"
                doc = {"id": f"{pdf.stem}#{heading}", "text": f"{header}\n{body}",
                       "source": f"{flyer['title']}, {flyer['date'][:4]} edition",
                       "date": flyer["date"], "doc_type": "guidance", "language": "de",
                       "geometry": None}  # general advice: applies everywhere
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                n += 1
            print(f"{flyer['file']}: {sum(1 for _ in sections(text))} sections")
    print(f"\nWrote {n} chunks to {OUT.relative_to(DATA.parent)}")