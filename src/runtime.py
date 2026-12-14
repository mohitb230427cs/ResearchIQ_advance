"""Cache corpus and retrieval index by file version; never cache API credentials."""
from functools import lru_cache
from src.config import INDEX_DIR, get_settings
from src.ingestion import load_corpus
from src.retrieval import HybridRetriever
from src.rag_engine import ResearchEngine

def corpus_version():
    path = INDEX_DIR / "corpus.json"
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None

@lru_cache(maxsize=1)
def _corpus(version):
    return load_corpus()

def current_corpus():
    return _corpus(corpus_version())

@lru_cache(maxsize=1)
def _retriever(version):
    _, chunks, figures = _corpus(version)
    return HybridRetriever(chunks, figures)

def current_engine(settings=None):
    version = corpus_version()
    papers, chunks, figures = _corpus(version)
    return ResearchEngine(papers, chunks, figures, settings or get_settings(), _retriever(version))
