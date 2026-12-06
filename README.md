# GeoRAG: spatial RAG for flood response

GeoRAG answers questions about places during a flood, in German or English:
*"Gibt es eine Notunterkunft bei Mayschoß?"*, *"Where is the closest pharmacy to Rech?"*,
*"Was soll ich während des Hochwassers tun?"*

It reproduces the retrieval method of **Spatial-RAG** (Yu et al., 2025, [arXiv 2502.18470](https://arxiv.org/abs/2502.18470))
and extends it with flood awareness. The case study is the **July 2021 flood in the Ahr valley**, Germany.


## What it adds to Spatial-RAG

- **Flood-aware ranking.** Places inside the observed flood area (Copernicus EMS) are never recommended.
  The answer says which places were removed and why.
- **Time-aware answers (no leakage).** A simulated date (`as_of`) decides what the system may know.
  On 13 July 2021 there was no flood map yet, and only guidance published before that date is used.
- **Facts computed in code.** Distances, the nearest place and counts are calculated in SQL.
  The LLM only parses the question and phrases the answer.
- **Separate evaluation of retrieval and safety**, against answer keys computed from geometry,
  not from the pipeline itself.

## How it works

```
question ──► 1. parse        LLM fills a fixed form (place type, place name, near/in, distance);
                             code validates every field and geocodes the name in our own table
         ──► 2. retrieve     PostGIS spatial filter + pgvector meaning search,
                             Pareto front on [meaning, distance], then a weighted score
         ──► 3. flood check  remove places in the flood area (only if a flood map existed at as_of)
         ──► 4. answer       grounded prompt with [1] citations and computed facts ──► LLM
```

| Part | Tool |
|---|---|
| Database | PostgreSQL 16 + PostGIS + pgvector (Docker), geometry in EPSG:25832 |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (German + English) |
| LLM | Ollama `llama3.2` (local); OpenAI optional |
| UI | Streamlit |

## Data

| Source | Used for | In this repo? |
|---|---|---|
| OpenStreetMap (© OpenStreetMap contributors, ODbL) | 720 places: pharmacies, hospitals, fire stations, schools, sports halls, community centres; settlements and municipalities | downloaded by script |
| Copernicus EMS **EMSR517** (July 2021) | observed flood extent, damage grades, summary tables | download manually |
| BBK flood guidance flyers (2015, 2023) | advice documents, filtered by publication date | not included; place the PDFs locally |

Flood information is stored in separate columns and is never written into the texts the model reads.

## Setup

Requirements: Python 3.10+, Docker, [Ollama](https://ollama.com).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d                 # database on localhost:5433
ollama pull llama3.2
```

Put the input data in place:
- `data/raw/emsr517/<product folder>/...`: the EMSR517 vector products (JSON) and summary tables (XLSX)
- `data/raw/guidance/`: `Empfehlung_Hochwasser.pdf`, `bbk-flyer-hochwasser.pdf`

Build the knowledge base (run in this order):

```bash
python src/georag/download_osm.py        # places from OpenStreetMap
python src/georag/flood_status.py        # flooded / dry / unknown per place (EMSR517)
python src/georag/docs_from_summary.py   # Copernicus summary documents
python src/georag/chunking.py            # BBK guidance chunks
python src/georag/build_kb.py            # one knowledge base: places + documents
python src/georag/index_kb.py            # embeddings + tables in PostGIS/pgvector
```

Ask questions:

```bash
streamlit run src/georag/app.py
python src/georag/retrieve.py "Wo ist die nächste Apotheke bei Rech?" --as-of 2021-07-15
```

If Chrome offers to translate the app, choose **Never translate this site**: translation breaks the page.

## Evaluation

```bash
python src/georag/make_qa.py                     # test questions + answer keys -> data/eval/
python src/georag/eval_retrieval.py              # flood-aware ranking, dev split
python src/georag/eval_retrieval.py --no-flood   # Spatial-RAG-style baseline
```

Answer keys come from a plain `ST_Distance` query, independent of the retrieval pipeline.
Villages used for prompt examples or hand tuning are excluded. Questions are split into dev and
test **by village**; tuning happens on dev only.

**Preliminary results (dev split, 9 shelter questions in flood-affected villages):**

| | Baseline | Flood-aware |
|---|---|---|
| Flooded places among the top 5 shown | 2.00 | **0.00** |

Metrics: hit@1, recall@5, NDCG@5, and flooded@5 (safety). Final numbers will be reported once on the test split.

## Limitations

- OpenStreetMap is incomplete, and no official list of emergency shelters is used: schools,
  sports halls and community centres are shown as *possible* shelters only.
- Parts of the valley are not covered by the flood maps; those places are marked "unknown".
- The LLM may know about the 2021 flood from its training data, which the date filter cannot prevent.
- The small local model sometimes ignores instructions; exact reasoning is therefore done in code.

## Project structure

```
src/georag/
  config.py               study area (bounding box), coordinate system
  download_osm.py          places from OpenStreetMap
  flood_status.py         flood status per place
  docs_from_summary.py    Copernicus summary documents
  chunking.py             BBK guidance chunks
  build_kb.py             knowledge base
  index_kb.py             PostGIS + pgvector tables
  llm.py                  LLM client (Ollama / OpenAI)
  parse.py                question -> validated, geocoded form
  retrieve.py             spatial + meaning retrieval, flood-aware ranking
  generate.py             grounded answer
  app.py                  Streamlit UI
  make_qa.py              test questions and answer keys
  eval_retrieval.py       retrieval and safety metrics
docker/, docker-compose.yml   database image
```