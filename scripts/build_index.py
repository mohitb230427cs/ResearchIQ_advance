"""Build a fresh portable corpus from local PDFs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ingestion import ingest_directory

if __name__ == "__main__":
    papers, chunks, figures, warnings = ingest_directory()
    from src.retrieval import HybridRetriever
    HybridRetriever(chunks, figures)
    print(f"Indexed {len(papers)} papers, {len(chunks)} chunks, {len(figures)} figures.")
    for warning in warnings:
        print(warning)
    if not papers or warnings:
        sys.exit(1)
