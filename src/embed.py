"""
src/embed.py
============
Embed text chunks and store/query a ChromaDB vector database.
"""

import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = str(Path(__file__).parent.parent / "data" / "chroma_db")
COLLECTION_NAME = "lca_papers"


def get_collection(reset: bool = False):
    """Return (or create) the ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Use OpenAI embeddings if key is set, else use a local sentence-transformer
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_key,
            model_name="text-embedding-3-small"
        )
    else:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"   # free, runs locally
        )

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def index_documents(documents: List[dict], reset: bool = False):
    """
    Add chunked documents to ChromaDB.
    documents: list of {"source": str, "chunk_id": int, "text": str}
    """
    collection = get_collection(reset=reset)
    existing = set(collection.get()["ids"])

    ids, texts, metas = [], [], []
    for doc in documents:
        doc_id = f"{doc['source']}__chunk{doc['chunk_id']}"
        if doc_id not in existing:
            ids.append(doc_id)
            texts.append(doc["text"])
            metas.append({"source": doc["source"], "chunk_id": doc["chunk_id"]})

    if ids:
        collection.add(ids=ids, documents=texts, metadatas=metas)
        print(f"  Indexed {len(ids)} new chunks.")
    else:
        print("  All chunks already indexed.")

    return collection


def query(collection, question: str, n_results: int = 5) -> List[dict]:
    """
    Semantic search: return top-n relevant chunks for a question.
    """
    results = collection.query(query_texts=[question], n_results=n_results)
    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "id":     results["ids"][0][i],
            "text":   results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "score":  results["distances"][0][i],
        })
    return hits
