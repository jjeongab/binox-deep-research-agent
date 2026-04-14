"""
ChromaDB-backed vector store for research memory.

WRITE: after every search result and answer, chunks are embedded and stored.
READ:  before each Claude call, semantic search retrieves relevant context.
"""
from __future__ import annotations

import uuid
from datetime import datetime

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from config.settings import CHROMA_COLLECTION, CHROMA_PERSIST_DIR


class VectorStore:
    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        collection_name: str = CHROMA_COLLECTION,
    ) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        ef = DefaultEmbeddingFunction()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert(
        self,
        text: str,
        metadata: dict | None = None,
        doc_id: str | None = None,
    ) -> str:
        """
        Store a text chunk with optional metadata.
        Returns the doc_id used.
        """
        doc_id = doc_id or str(uuid.uuid4())
        meta = {
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        self._collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[meta],
        )
        return doc_id

    def upsert_chunks(
        self,
        text: str,
        chunk_size: int,
        metadata: dict | None = None,
    ) -> list[str]:
        """Split text into chunks and upsert each. Returns list of doc_ids."""
        chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        ids = []
        for i, chunk in enumerate(chunks):
            meta = {**(metadata or {}), "chunk_index": i, "total_chunks": len(chunks)}
            ids.append(self.upsert(chunk, metadata=meta))
        return ids

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(self, query_text: str, n_results: int = 3) -> list[dict]:
        """
        Semantic search. Returns list of dicts:
        [{text, metadata, distance}] sorted by relevance (lowest distance first).
        """
        n_results = min(n_results, self.count())
        if n_results == 0:
            return []

        results = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        return [
            {"text": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(docs, metas, dists)
        ]

    # ── Stats ─────────────────────────────────────────────────────────────────

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Clear all stored documents (useful for fresh demo runs)."""
        self._client.delete_collection(CHROMA_COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
