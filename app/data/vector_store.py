"""Vector store adapter (ChromaDB for the MVP; Qdrant or equivalent in production).

Access control is enforced HERE, as a metadata filter applied before results leave the store.
Vector similarity alone is never treated as authorization (Section 9)."""
from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings

COLLECTION = "enterprise_docs"


class VectorStore:
    def __init__(self, path: str) -> None:
        self.client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))

    def _collection(self, embed_model: str | None = None):
        meta = {"hnsw:space": "cosine"}
        if embed_model:
            meta["embed_model"] = embed_model
        return self.client.get_or_create_collection(COLLECTION, metadata=meta)

    def reset(self, embed_model: str) -> None:
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:  # noqa: BLE001 - collection may not exist
            pass
        self._collection(embed_model)

    def indexed_model(self) -> str | None:
        try:
            return (self.client.get_collection(COLLECTION).metadata or {}).get("embed_model")
        except Exception:  # noqa: BLE001
            return None

    def add(self, ids: list[str], vectors: list[list[float]], texts: list[str], metadatas: list[dict]) -> None:
        self._collection().upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)

    def delete_document(self, doc_id: str) -> None:
        self._collection().delete(where={"doc_id": doc_id})

    def count(self) -> int:
        try:
            return self.client.get_collection(COLLECTION).count()
        except Exception:  # noqa: BLE001
            return 0

    def search(self, vector: list[float], *, max_rank: int, top_k: int) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []
        res = self._collection().query(
            query_embeddings=[vector],
            n_results=top_k,
            where={"classification_rank": {"$lte": max_rank}},   # authorization filter
        )
        hits = []
        for i, chunk_id in enumerate(res["ids"][0]):
            meta = res["metadatas"][0][i]
            hits.append({
                "chunk_id": chunk_id,
                "text": res["documents"][0][i],
                "score": round(1 - res["distances"][0][i], 3),
                **meta,
            })
        return hits


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore(str(get_settings().vector_dir))
    return _store


def set_vector_store(store: VectorStore | None) -> None:
    global _store
    _store = store
