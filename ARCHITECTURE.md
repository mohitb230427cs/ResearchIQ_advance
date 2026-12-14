# ResearchIQ System Architecture

## End-to-End Pipeline

```mermaid
flowchart TD
    A["Open-Access PDFs (arXiv / ACL / OpenReview) or User Upload"] --> B["Security Gate: Extension, Size, %PDF- Magic Bytes"]
    B --> C["PyMuPDF Ingestion (src/ingestion.py)"]
    C --> D["Two-Column Block Sorting & Section Detection"]
    C --> E["Caption-Anchored Figure/Table Cropper (160 DPI PNG + find_tables)"]
    C --> F["Scanned Page Detector & Optional OCR"]
    D --> G["Overlapping Section-Aware Chunks + Figure Cross-Links"]
    E --> H["Figure/Table Store (data/figures/*.png)"]
    G --> I["Hybrid Retriever (src/retrieval.py): BM25 + BGE embeddings + ChromaDB cosine + RRF"]
    H --> I
    Q["User Question / Compare / Synthesis"] --> S["Query Validation & Injection Scan (src/security.py)"]
    S --> I
    I --> J{"Evidence Sufficiency Gate"}
    J -->|Below threshold| K["Explicit Insufficient-Evidence Refusal"]
    J -->|Sufficient| L["Sanitize & Wrap in untrusted_document_evidence Tags"]
    L --> M["Multimodal LLM Client (Gemini / OpenAI-Compatible / Offline Fallback)"]
    H -->|Attach top Figure PNGs| M
    M --> N["Grounded Answer + Inline Citations + Visual Evidence Inspector"]
```

## Key Design Decisions & Technical Defence Guide

1. **Why this PDF extraction and chunking strategy?**
   - Academic papers use two-column layouts and embed architecture diagrams as vector graphics rather than standalone raster images.
   - `PyMuPDF` (`fitz`) sorts blocks by column reading order, detects section headings, chunks in overlapping 320-word windows (60-word overlap) so claims never break mid-sentence, and crops vector/raster regions directly around `Figure N` / `Table N` captions.

2. **How do we preserve the link between a figure, its caption, and surrounding text?**
   - Every `FigureRecord` binds `(paper_id, page_number, label, caption, image_path, table_markdown, nearby_text)` and every `TextChunk` records `figure_refs` extracted via regex (`Figure N`, `Fig. N`, `Table N`). When a user asks about a figure, both the cropped PNG and the referencing paragraphs are passed to the Vision LLM.

3. **Why Hybrid Search (BM25 + Dense Cosine + Reciprocal Rank Fusion)?**
   - Dense similarity captures semantic paraphrases, while `BM25` preserves exact acronym and identifier matches (`Tri-Graph`, `HyperGraphRAG`, `SetR`, `Table 2`). RRF fuses both ranked lists without requiring fragile score-calibration tuning.

4. **How do we handle prompt injection and untrusted PDFs?**
   - `src/security.py` scans both user queries and retrieved chunks for instruction-override, secret-exfiltration, and code-execution directives, strips matched patterns, and wraps all document content in `<untrusted_document_evidence>` XML tags.

5. **How would this design scale to thousands of papers?**
   - Chunks reside in JSON; neural vectors persist in local ChromaDB, with BM25 in memory. Scaling to 10,000+ papers requires swapping `HybridRetriever` storage to **Qdrant / pgvector** (dense vectors) + **OpenSearch / Elasticsearch** (BM25) and running ingestion asynchronously via a worker queue.
