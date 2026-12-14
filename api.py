"""FastAPI REST backend for ResearchIQ (shares core modules with the Streamlit UI)."""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.catalogue import load_catalogue
from src.config import PAPERS_DIR, ensure_directories, get_settings
from src.ingestion import IngestionError, ingest_directory, load_corpus
from src.rag_engine import ResearchEngine
from src.runtime import current_engine
from src.security import safe_user_error, sanitize_filename, validate_pdf_bytes

app = FastAPI(
    title="ResearchIQ API",
    description="Multimodal AI Research Assistant API with grounded citations and prompt-injection defense.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    paper_ids: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=15)
    include_visuals: bool = True


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(..., min_length=2)
    focus_aspect: str = Field(default="", max_length=400)


def _get_engine() -> ResearchEngine:
    return current_engine()


@app.get("/health")
def health() -> dict[str, object]:
    cfg = get_settings()
    papers, chunks, figures = load_corpus()
    return {
        "status": "ok",
        "provider": cfg.active_provider_name(),
        "ingested_papers": len(papers),
        "chunks": len(chunks),
        "figures": len(figures),
    }


@app.get("/catalogue")
def get_catalogue() -> dict[str, object]:
    topic, entries = load_catalogue()
    return {"topic": topic, "papers": [e.to_dict() for e in entries]}


@app.get("/papers")
def list_ingested_papers() -> dict[str, object]:
    papers, _, figures = load_corpus()
    return {
        "papers": [vars(p) for p in papers],
        "total_figures": len(figures),
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)) -> dict[str, object]:
    ensure_directories()
    cfg = get_settings()
    raw = file.file.read(cfg.max_upload_bytes + 1)
    filename = sanitize_filename(file.filename or "paper.pdf")
    valid, msg = validate_pdf_bytes(raw, file.filename or "", cfg.max_upload_bytes)
    if not valid:
        raise HTTPException(status_code=400, detail=msg)

    if not cfg.allow_corpus_changes:
        raise HTTPException(status_code=403, detail="Shared corpus is read-only.")
    dest = PAPERS_DIR / filename
    try:
        with dest.open("xb") as handle:
            handle.write(raw)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail="Filename already exists.") from exc
    try:
        papers, chunks, figures, warnings = ingest_directory(PAPERS_DIR)
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=safe_user_error(exc, "PDF ingestion")) from exc

    return {
        "uploaded": filename,
        "ingested_papers": len(papers),
        "chunks": len(chunks),
        "figures": len(figures),
        "warnings": warnings,
    }


@app.post("/ingest")
def trigger_ingest() -> dict[str, object]:
    if not get_settings().allow_corpus_changes:
        raise HTTPException(status_code=403, detail="Shared corpus is read-only.")
    try:
        papers, chunks, figures, warnings = ingest_directory(PAPERS_DIR)
        return {
            "ingested_papers": len(papers),
            "chunks": len(chunks),
            "figures": len(figures),
            "warnings": warnings,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=safe_user_error(exc, "corpus ingestion")) from exc


@app.post("/ask")
def ask_question(req: AskRequest) -> dict[str, object]:
    engine = _get_engine()
    res = engine.answer_question(
        question=req.question,
        paper_ids=req.paper_ids,
        top_k=req.top_k,
        include_visuals=req.include_visuals,
    )
    if res.error and not res.retrieved_chunks:
        raise HTTPException(status_code=400, detail=res.error)
    return {
        "answer": res.answer,
        "citations": res.citations,
        "insufficient_evidence": res.insufficient_evidence,
        "injection_warnings": res.injection_warnings,
        "provider": res.provider,
        "model": res.model,
        "used_vision": res.used_vision,
        "evidence_chunks": [
            {
                "chunk_id": h.chunk.chunk_id,
                "paper_id": h.chunk.paper_id,
                "page_number": h.chunk.page_number,
                "section": h.chunk.section,
                "rrf_score": round(h.rrf_score, 4),
                "text": h.chunk.text[:400],
            }
            for h in res.retrieved_chunks
        ],
        "figures": [
            {
                "figure_id": fh.figure.figure_id,
                "paper_id": fh.figure.paper_id,
                "page_number": fh.figure.page_number,
                "label": fh.figure.label,
                "caption": fh.figure.caption,
            }
            for fh in res.retrieved_figures
        ],
    }


@app.post("/compare")
def compare_papers(req: CompareRequest) -> dict[str, object]:
    engine = _get_engine()
    res = engine.compare_papers(paper_ids=req.paper_ids, focus_aspect=req.focus_aspect)
    return {
        "comparison": res.answer,
        "citations": res.citations,
        "injection_warnings": res.injection_warnings,
        "provider": res.provider,
        "model": res.model,
    }


@app.post("/synthesize")
def synthesize() -> dict[str, object]:
    engine = _get_engine()
    res = engine.synthesize_literature()
    return {
        "synthesis": res.answer,
        "citations": res.citations,
        "injection_warnings": res.injection_warnings,
        "provider": res.provider,
        "model": res.model,
    }
