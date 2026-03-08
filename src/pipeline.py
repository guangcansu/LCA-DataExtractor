"""
src/pipeline.py
===============
End-to-end pipeline: index PDFs → query → extract → save CSV.

Usage:
    python src/pipeline.py --query "CO2 emissions from cement production"
    python src/pipeline.py --index           # re-index all PDFs
    python src/pipeline.py --index --query "energy use in steel making"
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.ingest import load_all_pdfs
from src.embed import index_documents, query, get_collection
from src.extract import extract_lci

BASE_DIR = Path(__file__).parent.parent
PAPERS_DIR  = BASE_DIR / "data" / "papers"
EXTRACT_DIR = BASE_DIR / "data" / "extracted"


def run_pipeline(user_query: str, do_index: bool = False, n_results: int = 6):
    print("\n" + "="*60)
    print("LCA Data Extractor — RAG Pipeline")
    print("="*60)

    # Step 1: Index
    if do_index:
        print("\n[1/3] Loading and indexing PDFs...")
        docs = load_all_pdfs(str(PAPERS_DIR))
        collection = index_documents(docs, reset=True)
    else:
        print("\n[1/3] Loading existing index...")
        collection = get_collection()

    # Step 2: Retrieve
    print(f"\n[2/3] Searching for: '{user_query}'")
    hits = query(collection, user_query, n_results=n_results)
    chunks = [h["text"] for h in hits]
    sources = list({h["source"] for h in hits})
    print(f"  Found {len(hits)} relevant chunks from: {sources}")

    # Step 3: Extract
    print("\n[3/3] Extracting LCI data with LLM...")
    lci_data = extract_lci(chunks, question=user_query)
    print(f"  Extracted {len(lci_data)} LCI entries.")

    if not lci_data:
        print("  No LCI data found for this query.")
        return

    # Save
    df = pd.DataFrame(lci_data)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    safe_q = user_query[:40].replace(" ", "_").replace("/", "-")
    out_path = EXTRACT_DIR / f"{safe_q}.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✅ Saved to: {out_path}")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LCA Data Extractor")
    parser.add_argument("--query",  type=str, help="Question / search query")
    parser.add_argument("--index",  action="store_true", help="Re-index all PDFs first")
    parser.add_argument("--n",      type=int, default=6, help="Number of chunks to retrieve")
    args = parser.parse_args()

    if not args.query:
        args.query = "Extract all greenhouse gas emissions and energy flows"

    run_pipeline(args.query, do_index=args.index, n_results=args.n)
