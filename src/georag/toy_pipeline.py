"""
GeoRAG - Step 1: a tiny end-to-end spatial RAG pipeline on toy data.

Shape follows Spatial-RAG (Yu et al.):
    query -> spatial constraint -> SPARSE spatial filter (geometry)
          -> DENSE semantic scoring (embeddings)
          -> multi-objective ranking (spatial + semantic, Pareto front)
          -> grounded prompt with citations -> LLM

Everything here is deliberately small so you can read it in one sitting.
Later steps swap each piece for the real thing (PostGIS, real embeddings,
an LLM that parses the query, real flood data).

Run:
    python src/georag/toy_pipeline.py
    python src/georag/toy_pipeline.py --q "Where can I find medicine?" --lat 50.545 --lon 7.112 --radius 3000
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
KB_PATH = ROOT / "data" / "toy_kb.json"

# WGS84 lon/lat -> ETRS89 / UTM 32N (metres). Correct CRS for western Germany.
TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)


# ---------------------------------------------------------------- 1. data
@dataclass
class Doc:
    id: str
    type: str
    text: str
    lat: float
    lon: float
    geom_utm: Point  # geometry in metres, used for all distance maths


def load_kb(path: Path = KB_PATH) -> list[Doc]:
    docs = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        x, y = TO_UTM.transform(r["lon"], r["lat"])
        docs.append(Doc(r["id"], r["type"], r["text"], r["lat"], r["lon"], Point(x, y)))
    return docs


# ------------------------------------------------- 2. sparse spatial filter
class SpatialIndex:
    """R-tree over geometries. In Step 3 this becomes PostGIS (ST_DWithin)."""

    def __init__(self, docs: list[Doc]):
        self.docs = docs
        self.tree = STRtree([d.geom_utm for d in docs])

    def within(self, lat: float, lon: float, radius_m: float) -> list[tuple[Doc, float]]:
        x, y = TO_UTM.transform(lon, lat)
        q = Point(x, y)
        idx = self.tree.query(q.buffer(radius_m), predicate="intersects")
        hits = [(self.docs[i], q.distance(self.docs[i].geom_utm)) for i in idx]
        return sorted(hits, key=lambda t: t[1])


# ----------------------------------------------------- 3. dense semantics
class Embedder:
    """Uses a sentence-transformers model if installed, otherwise TF-IDF.
    TF-IDF is only a stand-in so the script runs anywhere."""

    def __init__(self, corpus: list[str], model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer

            self.st = SentenceTransformer(model)
            self.kind = f"dense ({model})"
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.st = None
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)
            self.kind = "tf-idf fallback (install sentence-transformers for real embeddings)"

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.st is not None:
            return self.st.encode(texts, normalize_embeddings=True)
        v = self.tfidf.transform(texts).toarray()
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------- 4. multi-objective ranking
def pareto_front(points: np.ndarray) -> np.ndarray:
    """Indices not dominated on any objective (higher is better on every column)."""
    keep = []
    for i, p in enumerate(points):
        dominated = np.any(np.all(points >= p, axis=1) & np.any(points > p, axis=1))
        if not dominated:
            keep.append(i)
    return np.array(keep, dtype=int)


def rank(query: str, hits: list[tuple[Doc, float]], emb: Embedder, radius_m: float,
         alpha: float = 0.6, k: int = 4) -> list[dict]:
    if not hits:
        return []
    docs = [d for d, _ in hits]
    dists = np.array([dist for _, dist in hits])

    q_vec = emb.encode([query])[0]
    d_vec = emb.encode([d.text for d in docs])
    sem = d_vec @ q_vec                    # cosine similarity
    spa = 1.0 - dists / radius_m           # 1 = at the query point, 0 = at the edge

    front = set(pareto_front(np.c_[sem, spa]).tolist())
    score = alpha * sem + (1 - alpha) * spa
    # Pareto-optimal docs first, then by weighted score
    order = sorted(range(len(docs)), key=lambda i: (i not in front, -score[i]))
    return [
        {"doc": docs[i], "dist_m": float(dists[i]), "sem": float(sem[i]),
         "spa": float(spa[i]), "score": float(score[i]), "pareto": i in front}
        for i in order[:k]
    ]


# --------------------------------------------- 5. grounded generation
def build_prompt(query: str, ranked: list[dict]) -> str:
    ctx = "\n".join(
        f"[{r['doc'].id}] ({r['doc'].type}, {r['dist_m']:.0f} m away) {r['doc'].text}" for r in ranked
    )
    return (
        "You are a flood emergency assistant. Answer ONLY from the context below. "
        "Cite sources like [doc01]. Mention distances. If the context is not enough, say so.\n\n"
        f"CONTEXT:\n{ctx}\n\nQUESTION: {query}\nANSWER:"
    )


def generate(prompt: str) -> str:
    """Calls an LLM if one is configured; otherwise returns the prompt so you can inspect it."""
    if os.getenv("GEORAG_LLM") == "ollama":
        # Ollama speaks the same "language" as the OpenAI API, so we reuse the
        # OpenAI client and just point it at your own laptop instead of the internet.
        from openai import OpenAI, APIConnectionError

        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # key is ignored
        try:
            r = client.chat.completions.create(
                model=os.getenv("GEORAG_MODEL", "llama3.2"),
                messages=[{"role": "user", "content": prompt}], temperature=0)
        except APIConnectionError:
            return "(Could not reach Ollama. Is the Ollama app running?)"
        return r.choices[0].message.content
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        r = OpenAI().chat.completions.create(
            model=os.getenv("GEORAG_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}], temperature=0)
        return r.choices[0].message.content
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic

        r = anthropic.Anthropic().messages.create(
            model=os.getenv("GEORAG_MODEL", "claude-haiku-5-5"), max_tokens=400,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    return "(no API key set - here is the prompt the LLM would receive)\n\n" + prompt


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="Where is the nearest shelter with drinking water?")
    ap.add_argument("--lat", type=float, default=50.5450)   # Bad Neuenahr-Ahrweiler
    ap.add_argument("--lon", type=float, default=7.1120)
    ap.add_argument("--radius", type=float, default=10_000)  # metres
    ap.add_argument("--alpha", type=float, default=0.6)      # weight on semantics
    a = ap.parse_args()

    docs = load_kb()
    index = SpatialIndex(docs)
    emb = Embedder([d.text for d in docs])

    hits = index.within(a.lat, a.lon, a.radius)
    print(f"Query: {a.q}\nLocation: ({a.lat}, {a.lon}), radius {a.radius:.0f} m")
    print(f"Embedder: {emb.kind}")
    print(f"Spatial filter kept {len(hits)}/{len(docs)} docs\n")

    ranked = rank(a.q, hits, emb, a.radius, a.alpha)
    print(f"{'id':6} {'type':9} {'dist_m':>7} {'sem':>5} {'spa':>5} {'score':>6} pareto")
    for r in ranked:
        print(f"{r['doc'].id:6} {r['doc'].type:9} {r['dist_m']:7.0f} {r['sem']:5.2f} "
              f"{r['spa']:5.2f} {r['score']:6.2f} {'*' if r['pareto'] else ''}")
    print("\n" + generate(build_prompt(a.q, ranked)))


if __name__ == "__main__":
    main()
