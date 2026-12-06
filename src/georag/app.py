"""Step 9: a small web demo of GeoRAG.

Run:  streamlit run src/georag/app.py      (then open the link it prints)
Needs: the database (docker compose up -d) and Ollama running.
"""
import pandas as pd
import psycopg
import streamlit as st
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from generate import answer
from parse import DB_URL
from retrieve import MODEL

SCENARIOS = {  # the simulated "today" (as_of) decides which documents may be used
    "Today (all information)": "9999",
    "13 July 2021 (before the flood)": "2021-07-13",
    "15 July 2021 (during the flood)": "2021-07-15",
    "1 August 2021 (after the flood)": "2021-08-01",
}
EXAMPLES = ["Wo ist die nächste Apotheke bei Dernau?", "Gibt es eine Notunterkunft bei Mayschoß?",
            "Wie viele Schulen gibt es in Bad Neuenahr-Ahrweiler?", "Was soll ich während des Hochwassers tun?"]


@st.cache_resource  # load once, not on every click
def resources():
    conn = psycopg.connect(DB_URL, autocommit=True)
    register_vector(conn)
    return conn, SentenceTransformer(MODEL)


st.set_page_config(page_title="GeoRAG", page_icon="🌊")
st.title("🌊 GeoRAG: flood questions for the Ahr valley")
st.caption("Research prototype. Answers come from OpenStreetMap, Copernicus EMS and BBK data. "
           "Not for real emergencies: call 112.")

as_of = SCENARIOS[st.sidebar.radio("Simulated date", list(SCENARIOS))]
flood_aware = st.sidebar.toggle("Flood-aware ranking", value=True,
                                help="Off = the Spatial-RAG baseline, which ignores flood information")
example = st.selectbox("Try an example, or write your own question below:", [""] + EXAMPLES)
question = st.text_input("Your question (German or English)", value=example)

if question:
    conn, model = resources()
    with st.spinner("Searching and writing the answer..."):
        q, results, text = answer(question, conn, model, as_of, flood_aware)
    st.subheader("Answer")
    st.write(text)

    with st.expander("How the question was understood"):
        st.write({"type": q.question_type, "looking for": q.categories, "place": q.resolved,
                  "relation": q.relation, "radius (m)": q.radius_m, "warnings": q.warnings})

    st.subheader("Sources")
    for i, r in enumerate(results, 1):
        dist = f" · {r['metres'] / 1000:.1f} km" if r.get("metres") is not None else ""
        icon = {"flooded": "🔴", "uncertain": "🟠", "dry": "🟢"}.get(r.get("flood", "").split(" (")[0], "⚪")
        flood = f" {icon} *{r['flood']}*" if r.get("flood") else ""
        st.markdown(f"**[{i}]**{dist}{flood}  \n{r['text']}")

    ids = [r["id"] for r in results if r.get("metres") is not None]
    if ids:  # map of the places found
        rows = conn.execute("""SELECT ST_Y(ST_Transform(ST_Centroid(geom), 4326)), ST_X(ST_Transform(ST_Centroid(geom), 4326))
                               FROM kb WHERE id = ANY(%s)""", (ids,)).fetchall()
        st.map(pd.DataFrame(rows, columns=["lat", "lon"]))
