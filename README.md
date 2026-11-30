# GeoRAG: flood-focused spatial RAG

A reproduction plus extension of **Spatial-RAG** (Yu et al., arXiv 2502.18470), applied to flood
response. The case study is the July 2021 Ahr valley flood in Germany.

## Step 1: toy end-to-end pipeline

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/georag/toy_pipeline.py
python src/georag/toy_pipeline.py --q "Where can I get medicine?" --radius 3000
```

Optional: `export OPENAI_API_KEY=...` (or `ANTHROPIC_API_KEY`) to get a real answer instead of the printed prompt.

`data/toy_kb.json` is **made-up toy data**. The place names and coordinates are real, but the
shelters, capacities and statuses are invented. It is only for testing the plumbing.

### Pipeline
```
question + location
   │
   ├─► 1. sparse spatial filter   (R-tree, buffer in metres, EPSG:25832)
   ├─► 2. dense semantic score     (sentence embeddings, cosine)
   ├─► 3. multi-objective ranking  (Pareto front on [semantic, spatial], then weighted sum)
   └─► 4. grounded prompt with [doc_id] citations ─► LLM
```
