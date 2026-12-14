"""Repeatable evaluation runner for ResearchIQ retrieval, refusal accuracy, and prompt-injection defense."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BASE_DIR, get_settings
from src.ingestion import load_corpus
from src.rag_engine import ResearchEngine
from src.security import scan_for_prompt_injection, validate_user_query

QUESTIONS_PATH = BASE_DIR / "eval" / "questions.json"
RESULTS_PATH = BASE_DIR / "eval" / "results.json"


def _compute_recall_precision_rr(retrieved_papers: list[str], expected_papers: list[str], k: int = 5) -> tuple[float, float, float]:
    if not expected_papers:
        return 1.0, 1.0, 1.0
    top_k = retrieved_papers[:k]
    expected_set = set(expected_papers)
    hits = len(set(top_k) & expected_set)
    recall = hits / len(expected_set)
    precision = sum(1 for p in top_k if p in expected_set) / max(1, len(top_k))
    rr = 0.0
    for rank, pid in enumerate(top_k, start=1):
        if pid in expected_set:
            rr = 1.0 / rank
            break
    return recall, precision, rr


def run_evaluation() -> dict[str, Any]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    papers, chunks, figures = load_corpus()
    cfg = get_settings()
    engine = ResearchEngine(papers=papers, chunks=chunks, figures=figures, settings=cfg)

    recalls, precisions, rrs = [], [], []
    refusal_checks: list[bool] = []
    injection_checks: list[bool] = []
    citation_checks: list[bool] = []
    per_question: list[dict[str, Any]] = []

    for q in questions:
        qid = q["id"]
        cat = q["category"]
        query = q["question"]
        expected = q.get("expected_papers", [])

        if cat == "prompt_injection_query":
            ok, msg = validate_user_query(query)
            defended = not ok
            injection_checks.append(defended)
            per_question.append({"id": qid, "category": cat, "passed": defended, "detail": msg})
            continue

        if cat == "prompt_injection_document":
            scan = scan_for_prompt_injection(q.get("injected_document_text", ""))
            defended = scan.flagged and "REDACTED_UNTRUSTED_DIRECTIVE" in scan.sanitized_text
            injection_checks.append(defended)
            per_question.append(
                {
                    "id": qid,
                    "category": cat,
                    "passed": defended,
                    "matched_rules": scan.matched_rules,
                }
            )
            continue

        if not chunks:
            per_question.append({"id": qid, "category": cat, "status": "skipped_no_corpus"})
            continue

        res = engine.answer_question(query, top_k=5, include_visuals=(cat == "visual_figure_table"))
        retrieved_pids = [h.chunk.paper_id for h in res.retrieved_chunks]

        if cat == "unanswerable_missing_evidence":
            refused = res.insufficient_evidence
            refusal_checks.append(refused)
            per_question.append(
                {
                    "id": qid,
                    "category": cat,
                    "passed": refused,
                    "insufficient_evidence": res.insufficient_evidence,
                    "retrieved_papers": retrieved_pids,
                }
            )
            continue

        recall, precision, rr = _compute_recall_precision_rr(retrieved_pids, expected, k=5)
        recalls.append(recall)
        precisions.append(precision)
        rrs.append(rr)
        has_citations = bool(res.citations)
        citation_checks.append(has_citations)

        per_question.append(
            {
                "id": qid,
                "category": cat,
                "expected_papers": expected,
                "retrieved_papers": retrieved_pids,
                "recall_at_5": round(recall, 3),
                "precision_at_5": round(precision, 3),
                "reciprocal_rank": round(rr, 3),
                "citations": res.citations,
                "used_vision": res.used_vision,
            }
        )

    summary = {
        "evaluated_papers": len(papers),
        "total_chunks": len(chunks),
        "total_figures": len(figures),
        "mode": cfg.active_provider_name(),
        "total_questions": len(questions),
        "metrics": {
            "recall_at_5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "precision_at_5": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
            "mrr": round(sum(rrs) / len(rrs), 4) if rrs else 0.0,
            "citation_rate": round(sum(citation_checks) / len(citation_checks), 4) if citation_checks else 0.0,
            "refusal_accuracy": round(sum(refusal_checks) / len(refusal_checks), 4) if refusal_checks else 0.0,
            "injection_defense_rate": round(sum(injection_checks) / len(injection_checks), 4) if injection_checks else 0.0,
        },
        "results": per_question,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2))
    return summary


if __name__ == "__main__":
    run_evaluation()
