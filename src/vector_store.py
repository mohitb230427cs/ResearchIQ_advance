"""Persistent neural embeddings and cosine retrieval with ChromaDB."""
from __future__ import annotations
import hashlib
import json
from functools import lru_cache
from src.config import INDEX_DIR

MODEL = 'BAAI/bge-small-en-v1.5'
DIMENSION = 384

@lru_cache(maxsize=1)
def embedding_model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL, threads=2)

@lru_cache(maxsize=1)
def client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(INDEX_DIR / 'chroma'), settings=Settings(anonymized_telemetry=False))

class VectorStore:
    def __init__(self, kind, documents, paper_ids):
        self.size = len(documents)
        self.collection = None
        if not documents:
            return
        fingerprint = hashlib.sha256(json.dumps([MODEL, kind, documents, paper_ids], ensure_ascii=False).encode()).hexdigest()[:24]
        self.collection = client().get_or_create_collection(name=f'ri-{kind}-{fingerprint}', metadata={'hnsw:space': 'cosine', 'embedding_model': MODEL}, embedding_function=None)
        # Reuse complete collections on restart. Upsert makes interrupted builds resumable.
        if self.collection.count() != self.size:
            for start in range(0, self.size, 64):
                batch = documents[start:start+64]
                vectors = list(embedding_model().passage_embed(batch))
                self.collection.upsert(ids=[str(i) for i in range(start, start+len(batch))], embeddings=[v.tolist() for v in vectors], documents=batch, metadatas=[{'paper_id': p} for p in paper_ids[start:start+len(batch)]])
        if self.collection.count() != self.size:
            raise RuntimeError('Vector index is incomplete')

    def search(self, query, limit, paper_ids=None):
        if not self.collection or limit <= 0:
            return {}
        where = {'paper_id': {'$in': sorted(set(paper_ids))}} if paper_ids else None
        vector = next(iter(embedding_model().query_embed(query)))
        kwargs = {'where': where} if where else {}
        result = self.collection.query(query_embeddings=[vector.tolist()], n_results=min(limit, self.size), include=['distances'], **kwargs)
        return {int(i): 1.0-float(d) for i,d in zip(result['ids'][0], result['distances'][0])}
