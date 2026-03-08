"""
app/app.py
==========
Streamlit web UI for the LCA Data Extractor.

Run:
    streamlit run app/app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
from pathlib import Path

from src.ingest import load_all_pdfs
from src.embed import index_documents, query, get_collection
from src.extract import extract_lci

BASE_DIR   = Path(__file__).parent.parent
PAPERS_DIR = BASE_DIR / "data" / "papers"

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="LCA Data Extractor",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 LCA Data Extractor")
st.caption("Upload LCA papers or EPD reports → ask questions → get structured LCI data")

# ── Sidebar: settings ────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    openai_key = st.text_input("OpenAI API Key", type="password",
                                help="Leave blank to use local Ollama")
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    ollama_model = st.text_input("Ollama Model (local)",
                                  placeholder="e.g. llama3",
                                  help="Used if no OpenAI key is set")
    if ollama_model:
        os.environ["OLLAMA_MODEL"] = ollama_model

    n_chunks = st.slider("Chunks to retrieve", 3, 10, 6)
    st.markdown("---")
    st.markdown("**How to use:**\n1. Upload PDF(s)\n2. Click Index\n3. Ask a question\n4. Download CSV")

# ── Upload PDFs ───────────────────────────────────────────────
st.header("1️⃣  Upload PDF Papers / EPD Reports")
uploaded = st.file_uploader("Upload one or more PDFs", type="pdf",
                              accept_multiple_files=True)

if uploaded:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    for f in uploaded:
        path = PAPERS_DIR / f.name
        with open(path, "wb") as out:
            out.write(f.read())
    st.success(f"Saved {len(uploaded)} file(s) to `data/papers/`")

# ── Index ─────────────────────────────────────────────────────
st.header("2️⃣  Index Documents")
if st.button("🔄 Index all PDFs in data/papers/"):
    with st.spinner("Loading and indexing PDFs..."):
        docs = load_all_pdfs(str(PAPERS_DIR))
        if not docs:
            st.warning("No PDFs found in data/papers/")
        else:
            collection = index_documents(docs, reset=True)
            st.success(f"Indexed {len(docs)} chunks from {len(uploaded or [])} files.")

# ── Query ─────────────────────────────────────────────────────
st.header("3️⃣  Ask a Question")

example_queries = [
    "CO2 emissions from cement production per tonne",
    "Energy consumption in steel manufacturing",
    "Water use in agricultural processes",
    "Greenhouse gas emissions from transportation",
    "Extract all emission factors",
]
query_text = st.selectbox("Example queries", [""] + example_queries)
custom_query = st.text_input("Or type your own question", value=query_text)

if st.button("🔍 Extract LCI Data") and custom_query:
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_MODEL")):
        st.error("Set an OpenAI API Key or Ollama model in the sidebar first.")
    else:
        with st.spinner("Searching and extracting..."):
            try:
                collection = get_collection()
                hits = query(collection, custom_query, n_results=n_chunks)
                chunks = [h["text"] for h in hits]

                st.subheader("📄 Retrieved Chunks")
                for h in hits:
                    with st.expander(f"{h['source']} (score: {h['score']:.3f})"):
                        st.text(h["text"][:600] + "...")

                lci_data = extract_lci(chunks, question=custom_query)

                if lci_data:
                    df = pd.DataFrame(lci_data)
                    st.subheader("📊 Extracted LCI Data")
                    st.dataframe(df, use_container_width=True)

                    csv = df.to_csv(index=False).encode("utf-8")
                    st.download_button("⬇️ Download CSV", csv,
                                       file_name="lci_extracted.csv",
                                       mime="text/csv")
                else:
                    st.warning("No LCI data found. Try a different query or add more papers.")

            except Exception as e:
                st.error(f"Error: {e}")
