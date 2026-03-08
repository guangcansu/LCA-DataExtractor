# 🌱 LCA-DataExtractor

**LLM-powered Life Cycle Inventory (LCI) data extraction from scientific papers and EPD reports.**

Upload PDFs → semantic search → GPT-4o (or local LLM) extracts structured emission factors, energy flows, and material inputs — ready for your LCA model.

---

## How It Works

```
PDF Papers / EPD Reports
        │
        ▼
  [1] PDF Parsing (PyMuPDF)
        │
        ▼
  [2] Chunking + Embedding (ChromaDB + OpenAI / sentence-transformers)
        │
        ▼
  [3] Semantic Search (user query → top-k relevant chunks)
        │
        ▼
  [4] LLM Extraction (GPT-4o or Ollama → structured JSON)
        │
        ▼
  Structured LCI Table (CSV)
```

---

## Project Structure

```
LCA-DataExtractor/
│
├── data/
│   ├── papers/          ← Put your PDF papers here
│   └── extracted/       ← Output CSVs saved here
│
├── src/
│   ├── ingest.py        ← PDF loading and chunking
│   ├── embed.py         ← ChromaDB vector store
│   ├── extract.py       ← LLM extraction (OpenAI / Ollama)
│   └── pipeline.py      ← End-to-end CLI pipeline
│
├── app/
│   └── app.py           ← Streamlit web UI
│
├── notebooks/           ← Jupyter demo notebooks
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/LCA-DataExtractor.git
cd LCA-DataExtractor

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

**Option A — OpenAI (recommended):**
```
OPENAI_API_KEY=sk-...
```

**Option B — Local Ollama (free, no internet needed):**
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3
# Set in .env:
OLLAMA_MODEL=llama3
```

### 3. Add PDFs

Drop your LCA papers or EPD reports into `data/papers/`.

### 4a. Run via CLI

```bash
# Index PDFs and extract data
python src/pipeline.py --index --query "CO2 emissions from cement production"

# Query without re-indexing
python src/pipeline.py --query "energy use in steel making"
```

### 4b. Run the Web UI

```bash
streamlit run app/app.py
```

Open http://localhost:8501 in your browser.

---

## Output Format

Each extracted LCI entry has:

| Field | Description |
|-------|-------------|
| `flow` | Substance / energy name (e.g. "CO₂", "electricity") |
| `value` | Numeric value |
| `unit` | Unit (e.g. kg, MJ, m³) |
| `compartment` | air / water / soil / energy / material |
| `direction` | input / output |
| `process` | Industrial process it belongs to |
| `source` | Paper/report it was extracted from |

Example output:

| flow | value | unit | compartment | direction | process | source |
|------|-------|------|-------------|-----------|---------|--------|
| CO₂ | 820 | kg/tonne | air | output | cement clinker production | Smith2022.pdf |
| electricity | 110 | kWh/tonne | energy | input | cement clinker production | Smith2022.pdf |

---

## Supported LLM Backends

| Backend | Setup | Cost |
|---------|-------|------|
| OpenAI GPT-4o | `OPENAI_API_KEY` | ~$0.01/query |
| Ollama (llama3, mistral…) | Local install | Free |

---

## License

MIT License
