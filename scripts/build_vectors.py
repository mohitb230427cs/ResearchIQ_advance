"""Build neural vectors from the bundled corpus without reprocessing PDFs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ingestion import load_corpus
from src.retrieval import HybridRetriever
from src.vector_store import MODEL, DIMENSION
if __name__ == '__main__':
    papers, chunks, figures = load_corpus()
    if not chunks:
        raise SystemExit('No chunks found; run scripts/build_index.py first.')
    HybridRetriever(chunks, figures)
    print(f'{MODEL}: {DIMENSION} dimensions; {len(papers)} papers, {len(chunks)} chunks, {len(figures)} visual records indexed.')
