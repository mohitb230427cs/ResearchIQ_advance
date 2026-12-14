# ResearchIQ — Multimodal AI Research Assistant

ResearchIQ is a deployable, evidence-grounded multimodal AI research assistant built to ingest, index, visually inspect, compare, and synthesize recent open-access AI/ML research papers—including their figures, architecture diagrams, charts, and tables.

## Selected Research Topic

**Topic 1: Advanced Retrieval-Augmented Generation (RAG)**
Sub-areas covered: GraphRAG, Hypergraph RAG, Multimodal Knowledge-Graph RAG, Set Selection / Reranking, and Fine-Grained Contextual Retrieval.

## Key Features

- **Layout-Aware PDF Ingestion (`src/ingestion.py`)**: Two-column reading-order extraction with PyMuPDF, section-aware overlapping chunking, structured table extraction (`find_tables()`), scanned-page fallback handling, and caption-anchored PNG cropping for both vector diagrams and raster charts.
- **Hybrid Retrieval + RRF (`src/retrieval.py`)**: Combines `BM25Okapi` lexical matching with FastEmbed BGE neural embeddings in ChromaDB dense cosine similarity fused via Reciprocal Rank Fusion (RRF), plus dedicated figure/table retrieval.
- **Multimodal Visual Understanding (`src/llm_client.py`, `src/rag_engine.py`)**: Attaches extracted figure/diagram/table PNGs directly to Gemini / OpenAI-compatible Vision LLMs alongside caption and referencing paragraphs.
- **Cross-Paper Comparison & Literature Synthesis**: Compares 2+ papers across objectives, methodology, architecture, benchmarks, and trade-offs, and separates `[Paper Evidence Synthesis]` from `[AI-Generated Synthesis & Suggested Research Directions]`.
- **Security & Responsible AI (`src/security.py`)**: Strict PDF validation (`%PDF-` header, size, sanitized filenames), query validation, prompt-injection sanitization inside `<untrusted_document_evidence>` tags, environment-only secrets, and honest insufficient-evidence refusal.
- **Dual Interface (`app.py` + `api.py`)**: Clean 4-tab Streamlit web UI plus a FastAPI REST backend.

## Curated Paper Catalogue (`data/catalogue.json`)

> **License Note:** Paper PDFs are included in this local ZIP from the supplied original project, but excluded from Git by default. Verify each source license before publicly redistributing PDFs, extracted figures, or full-text indices. Run `python scripts/download_papers.py` (or use the UI button) to fetch them locally from their official open-access sources.

| ID | Title | Year | Source | Identifier | Type |
|---|---|---|---|---|---|
| P1 | LinearRAG: Linear Graph Retrieval Augmented Generation on Large-scale Corpora | 2025 | arXiv / OpenReview | `arXiv:2510.10114` | Original Research |
| P2 | HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation | 2025 | arXiv | `arXiv:2503.21322` | Original Research |
| P3 | GraphRAG-Bench: Challenging Domain-Specific Reasoning for Evaluating Graph RAG | 2025 | arXiv / OpenReview | `arXiv:2506.02404` | Original Research (Benchmark) |
| P4 | mKG-RAG: Leveraging Multimodal Knowledge Graphs in RAG for Knowledge-intensive VQA | 2025 | arXiv | `arXiv:2508.05318` | Original Research |
| P5 | MegaRAG: Multimodal Knowledge Graph-Based Retrieval Augmented Generation | 2025 | arXiv | `arXiv:2512.20626` | Original Research |
| P6 | Shifting from Ranking to Set Selection for Retrieval Augmented Generation (SetR) | 2025 | ACL Anthology | `2025.acl-long.861` | Original Research |
| P7 | Fine-grained Knowledge Enhancement for Retrieval-Augmented Generation | 2025 | ACL Anthology | `2025.findings-acl.522` | Original Research |
| P8 | Retrieval-Augmented Generation with Graphs (GraphRAG) | 2025 | arXiv | `arXiv:2501.00309` | Survey |
| P9 | A Survey of Multimodal Retrieval-Augmented Generation | 2025 | arXiv | `arXiv:2504.08748` | Survey |

## Tech Stack (Simple & Deployable)

| Layer | Technology | Why Chosen |
|---|---|---|
| Language | Python 3.12 | Fast prototyping, unified AI/PDF ecosystem |
| UI | Streamlit | Zero-boilerplate interactive tabs + image gallery; 1-click deploy |
| REST API | FastAPI + Uvicorn | Clean typed endpoints for API-backed demo & integration |
| PDF & Visuals | PyMuPDF (`fitz`) | Fast multi-column text, table extraction, and vector/raster figure crops |
| Retrieval | `rank-bm25` + FastEmbed + ChromaDB + RRF | CPU ONNX inference; first run downloads model weights |
| Multimodal LLM | Google Gemini (`google-genai`) / OpenAI-compatible | Native multimodal image + text reasoning with offline extractive fallback |
| Testing & Eval | `pytest` + custom RAG eval script (`eval/run_eval.py`) | Reproducible `Recall@5`, `MRR`, refusal, and prompt-injection checks |

## Quick Start (Local)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt

# 2. Configure environment variables (never commit .env!)
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux
# Edit .env and add your GEMINI_API_KEY (or OPENAI_API_KEY)

# 3. Download curated open-access papers & build index
python scripts/download_papers.py
python scripts/build_index.py

# 4. Run Streamlit UI
streamlit run app.py

# (Optional) Run FastAPI backend in another terminal
uvicorn api:app --host 127.0.0.1 --port 8000
```

## Deployment Options

### Option 1: Streamlit Community Cloud (Fastest, Free)
1. Push repository to GitHub (`.gitignore` excludes `.env` and downloaded PDFs).
2. Connect repo on [share.streamlit.io](https://share.streamlit.io), set main file to `app.py`.
3. Add `GEMINI_API_KEY` in Streamlit App Secrets.
4. Include the clean prebuilt `data/index/corpus.json` and referenced `data/figures/` in the repository if redistribution is permitted. Otherwise build them in a trusted environment from the official PDFs. Keep `ALLOW_CORPUS_CHANGES=false` on public deployments.

### Option 2: Docker / Render / Railway / Cloud Run
```bash
docker compose up --build
```
- Streamlit UI: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`

## Running Tests & Evaluation

```bash
# Run automated unit & integration tests
python -m pytest -v

# Run the 16-question RAG & security evaluation benchmark
python eval/run_eval.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the system diagram and technical defence walkthrough, and [eval/questions.json](eval/questions.json) for the full 16-question evaluation benchmark.

## Design Decisions, Limitations, Risks & Improvements

- **Design Decision — Caption-Anchored Figure Cropping**: Instead of relying only on `page.get_images()` (which misses LaTeX/TikZ vector diagrams), ResearchIQ renders the bounding region above `Figure N` captions and below `Table N` captions at 160 DPI.
- **Embedding limitation:** BGE indexes text and figure captions, not image pixels. Gemini vision interprets retrieved images. First run requires model download; retrieval thresholds require evaluation.
- **Known Risk — OCR on Pure-Image Scans**: If a PDF page is a pure scanned image and the `tesseract` binary is absent on the host, ResearchIQ flags `needs_ocr=True` and renders a page image for manual inspection; automatic visual retrieval of scanned pages is not guaranteed.
- **Proposed Improvements**: (1) Add `gemini-embedding-001` + Qdrant/pgvector hybrid backend for 10,000+ papers; (2) add claim-level NLI citation verification; (3) store extracted figures in object storage (S3/GCS) for stateless cloud scaling.

## Acknowledgments

- Open-access research papers from **arXiv**, **ACL Anthology**, and **OpenReview**.
- Built with PyMuPDF, Streamlit, FastAPI, `rank-bm25`, `scikit-learn`, and Google GenAI SDK.
- AI coding assistance was used to scaffold and accelerate implementation; tests cover selected behavior, not complete production security.

## Neural vector database setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/build_vectors.py
python -m streamlit run app.py
```

Add your Gemini API key to `.env` for generated multimodal answers. The bundled corpus has 9 papers, 767 text chunks and 116 visual records. The first vector build downloads the BGE model and stores two collections under `data/index/chroma/`. Later runs reuse complete collections. Corpus changes create a new fingerprinted collection. Remove obsolete collections manually when no app or API process is using the database. For public multi-worker deployments use a server-backed vector database instead of sharing this local directory between processes. The visual collection embeds captions, table text and nearby text; it does not embed image pixels. Actual images are passed to the vision LLM.

The retrieval thresholds are initial heuristics; evaluate with `python eval/run_eval.py` after installation.
