"""Step 3.2: load the knowledge base into PostGIS + pgvector, with multilingual embeddings.

Creates table `kb` (dropping an old one), embeds every text, inserts all rows,
builds the spatial (GiST) and vector (HNSW) indexes, then runs one demo query that
combines a spatial filter with meaning search.

Run:  python src/georag/index_kb.py
Database: GEORAG_DB_URL, default postgresql://georag:georag@localhost:5433/georag
"""
import json
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from build_kb import settlements_and_municipalities

DATA = Path(__file__).resolve().parents[2] / "data"
KB = DATA / "kb" / "knowledge_base.jsonl"
DB_URL = os.getenv("GEORAG_DB_URL", "postgresql://georag:georag@localhost:5433/georag")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 384 dims, 50+ languages

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS kb;
CREATE TABLE kb (
    id               TEXT PRIMARY KEY,
    doc_type         TEXT NOT NULL,          -- place | copernicus_summary | guidance
    text             TEXT NOT NULL,          -- embedded, and read by the LLM
    source           TEXT,
    date             TEXT,                   -- '2015', '2021-07-16'; NULL = current OSM
    language         TEXT,
    category         TEXT,                   -- places only
    settlement       TEXT,
    municipality     TEXT,
    flood_status     TEXT,                   -- flood info: separate, never in the text
    dist_to_flood_m  REAL,
    damage           TEXT,
    mentions_flood   BOOLEAN,
    osm_description  TEXT,
    geom             geometry(Geometry, 25832),   -- metres, so ST_DWithin(..., 3000) = 3 km
    embedding        vector(384)
);
"""
INDEXES = """
CREATE INDEX kb_geom_idx ON kb USING gist (geom);
CREATE INDEX kb_embedding_idx ON kb USING hnsw (embedding vector_cosine_ops);
CREATE INDEX kb_type_idx ON kb (doc_type, category);
ANALYZE kb;
"""
COLUMNS = ["id", "doc_type", "text", "source", "date", "language", "category", "settlement",
           "municipality", "flood_status", "dist_to_flood_m", "damage", "mentions_flood", "osm_description"]
INSERT = f"""
INSERT INTO kb ({", ".join(COLUMNS)}, geom, embedding)
VALUES ({", ".join(["%s"] * len(COLUMNS))},
        ST_Transform(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326), 25832),  -- lon/lat -> metres
        %s)
"""

REF_SCHEMA = """
DROP TABLE IF EXISTS ref_places;
CREATE TABLE ref_places (name TEXT, kind TEXT, geom geometry(Geometry, 25832));
CREATE INDEX ref_places_geom_idx ON ref_places USING gist (geom);
"""
REF_INSERT = "INSERT INTO ref_places VALUES (%s, %s, ST_Transform(ST_GeomFromText(%s, 4326), 25832))"

DEMO = """
-- Spatial filter + meaning search in ONE query (the core idea of Spatial-RAG)
SELECT text,
       round(ST_Distance(geom, here)::numeric) AS metres,
       round((1 - (embedding <=> %(q)s))::numeric, 2) AS similarity
FROM kb, ST_Transform(ST_SetSRID(ST_MakePoint(7.0447, 50.5345), 4326), 25832) AS here  -- Dernau
WHERE doc_type = 'place' AND ST_DWithin(geom, here, 5000)                             -- within 5 km
ORDER BY embedding <=> %(q)s                                                         -- closest meaning
LIMIT 5;
"""

if __name__ == "__main__":
    items = [json.loads(line) for line in KB.read_text(encoding="utf-8").splitlines()]
    print(f"Embedding {len(items)} texts with {MODEL} (first run downloads the model)...")
    model = SentenceTransformer(MODEL)
    vectors = model.encode([it["text"] for it in items], batch_size=32,
                           normalize_embeddings=True, show_progress_bar=True)

    with psycopg.connect(DB_URL) as conn:
        conn.execute(SCHEMA)
        register_vector(conn)  # lets psycopg send numpy arrays as pgvector values
        with conn.cursor() as cur:
            cur.executemany(INSERT, [
                [it.get(c) for c in COLUMNS]
                + [json.dumps(it["geometry"]) if it.get("geometry") else None, vec]
                for it, vec in zip(items, vectors)])
        conn.execute(INDEXES)
        n = conn.execute("SELECT doc_type, count(*) FROM kb GROUP BY 1 ORDER BY 2 DESC").fetchall()
        print("\nLoaded:", ", ".join(f"{t} {c}" for t, c in n))

        # Reference places for the parser (Step 4): look up "Dernau" -> geometry
        settlements, municipalities = settlements_and_municipalities()
        conn.execute(REF_SCHEMA)
        with conn.cursor() as cur:
            cur.executemany(REF_INSERT, [(name, "settlement", g.wkt) for name, g in settlements]
                                       + [(name, "municipality", g.wkt) for name, g in municipalities])
        # Our named places as references too ("near the Hirsch Apotheke"); the name is the text before the comma
        conn.execute("""INSERT INTO ref_places SELECT split_part(text, ',', 1), 'poi', geom
                        FROM kb WHERE doc_type = 'place' AND text NOT LIKE 'A %'""")
        print(f"Reference places: {len(settlements)} settlements, {len(municipalities)} municipalities")

        question = "Wo bekomme ich Medikamente?"  # "Where can I get medicine?"
        print(f'\nDemo: "{question}", places within 5 km of Dernau')
        q = model.encode(question, normalize_embeddings=True)
        for text, metres, sim in conn.execute(DEMO, {"q": q}).fetchall():
            print(f"  {sim}  {metres:>5} m  {text[:90]}")
