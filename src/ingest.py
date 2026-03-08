"""
src/ingest.py
=============
Load and chunk PDF papers / EPD reports into text segments
ready for embedding.
"""

import os
from pathlib import Path
from typing import List

import fitz  # PyMuPDF


def load_pdf(pdf_path: str) -> str:
    """Extract full text from a PDF file."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.
    chunk_size: characters per chunk
    overlap   : overlap between consecutive chunks
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def load_all_pdfs(folder: str) -> List[dict]:
    """
    Load all PDFs from a folder.
    Returns list of {"source": filename, "chunk_id": int, "text": str}
    """
    documents = []
    for pdf_file in Path(folder).glob("*.pdf"):
        print(f"  Loading: {pdf_file.name}")
        text = load_pdf(str(pdf_file))
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            documents.append({
                "source": pdf_file.name,
                "chunk_id": i,
                "text": chunk
            })
    print(f"  Total chunks: {len(documents)}")
    return documents


if __name__ == "__main__":
    BASE_DIR = Path(__file__).parent.parent
    docs = load_all_pdfs(str(BASE_DIR / "data" / "papers"))
    print(f"\nExample chunk:\n{docs[0]['text'][:300] if docs else 'No PDFs found'}")
