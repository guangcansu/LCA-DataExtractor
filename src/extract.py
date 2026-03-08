"""
src/extract.py
==============
Use an LLM to extract structured LCI (Life Cycle Inventory) data
from retrieved text chunks.

Supports:
  - OpenAI GPT-4o  (set OPENAI_API_KEY)
  - Local Ollama   (set OLLAMA_MODEL, e.g. "llama3")
"""

import json
import os
from typing import List

LCI_SCHEMA = """
Extract Life Cycle Inventory (LCI) data from the text below.
Return a JSON array. Each item must have these fields:
  - "flow"          : name of the substance/energy flow (string)
  - "value"         : numeric value (number or null)
  - "unit"          : unit of measurement (string)
  - "compartment"   : "air" | "water" | "soil" | "energy" | "material" | "other"
  - "direction"     : "input" | "output"
  - "process"       : the industrial process this belongs to (string)
  - "source"        : paper/report title or section if mentioned (string)

If no LCI data is found, return an empty array [].
Only return valid JSON, no explanation.
"""


def extract_with_openai(chunks: List[str], question: str) -> List[dict]:
    """Extract LCI data using OpenAI GPT-4o."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    context = "\n\n---\n\n".join(chunks)

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        messages=[
            {"role": "system", "content": LCI_SCHEMA},
            {"role": "user",   "content": f"Question: {question}\n\nContext:\n{context}"}
        ]
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)


def extract_with_ollama(chunks: List[str], question: str,
                        model: str = "llama3") -> List[dict]:
    """Extract LCI data using a local Ollama model."""
    import requests

    context = "\n\n---\n\n".join(chunks)
    prompt = f"{LCI_SCHEMA}\n\nQuestion: {question}\n\nContext:\n{context}"

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False}
    )
    raw = resp.json()["response"].strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)


def extract_lci(chunks: List[str], question: str = "Extract all LCI data") -> List[dict]:
    """
    Auto-select backend: OpenAI if key is set, else Ollama.
    """
    if os.getenv("OPENAI_API_KEY"):
        return extract_with_openai(chunks, question)
    elif os.getenv("OLLAMA_MODEL"):
        return extract_with_ollama(chunks, question, model=os.environ["OLLAMA_MODEL"])
    else:
        raise EnvironmentError(
            "Set OPENAI_API_KEY (for GPT-4o) or OLLAMA_MODEL (for local Ollama)."
        )
