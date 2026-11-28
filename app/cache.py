"""Semantic cache using ChromaDB + Sentence-Transformers.

This module provides:
- cosine_similarity(): Compute cosine similarity between two embedding vectors.
- SemanticCache: Stores query embeddings and answers in ChromaDB and retrieves
  cached responses when a new query is semantically similar above a threshold.
- get_cache(): Return a lazily-initialized default SemanticCache singleton.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import CacheLookupResult, CacheStats

# Module-level embedder cache so repeated SemanticCache instances (e.g. in tests)
# reuse the loaded SentenceTransformer weights instead of reloading from disk.
_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}


def _get_embedder(model_name: str) -> SentenceTransformer:
    """Load (or return cached) SentenceTransformer model."""
    if model_name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


def cosine_similarity(vec_a: list[float] | np.ndarray, vec_b: list[float] | np.ndarray) -> float:
    """Compute cosine similarity between two vectors in [-1.0, 1.0]."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticCache:
    """Vector-backed semantic cache using ChromaDB and Sentence-Transformers."""

    def __init__(
        self,
        collection_name: str | None = None,
        similarity_threshold: float | None = None,
        embedding_model: str | None = None,
        persist_dir: str | None = ...,  # type: ignore[assignment]
    ) -> None:
        self.collection_name = collection_name or settings.cache_collection_name
        self.similarity_threshold = (
            settings.cache_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        self.embedding_model_name = embedding_model or settings.embedding_model
        self.persist_dir = (
            settings.chroma_persist_dir if persist_dir is ... else persist_dir
        )

        self._embedder = _get_embedder(self.embedding_model_name)

        if self.persist_dir:
            self._client: chromadb.ClientAPI = chromadb.PersistentClient(
                path=self.persist_dir
            )
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for *text*."""
        normalized = " ".join(text.strip().split())
        vector = self._embedder.encode(normalized, normalize_embeddings=True)
        return vector.tolist()

    def lookup(
        self,
        query: str,
        threshold: float | None = None,
    ) -> CacheLookupResult | None:
        """Search for a semantically similar cached query.

        Returns a ``CacheLookupResult`` if the closest match meets or exceeds
        ``threshold`` (defaulting to ``self.similarity_threshold``), else ``None``.
        """
        if self._collection.count() == 0:
            return None

        effective_threshold = (
            self.similarity_threshold if threshold is None else threshold
        )
        query_embedding = self.embed(query)

        results: dict[str, Any] = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )

        distances = results.get("distances") or []
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []

        if not distances or not distances[0]:
            return None

        # ChromaDB cosine distance = 1 - cosine_similarity
        distance = float(distances[0][0])
        similarity = round(max(-1.0, min(1.0, 1.0 - distance)), 4)

        if similarity < effective_threshold:
            return None

        matched_query = str(documents[0][0])
        meta = metadatas[0][0] or {}

        return CacheLookupResult(
            matched_query=matched_query,
            response=str(meta.get("response", "")),
            model_used=str(meta.get("model_used", "unknown")),
            complexity=str(meta.get("complexity", "unknown")),
            similarity=similarity,
        )

    def store(
        self,
        query: str,
        response: str,
        model_used: str,
        complexity: str = "unknown",
    ) -> str:
        """Embed *query* and store it along with its response metadata."""
        normalized = " ".join(query.strip().split())
        entry_id = str(uuid.uuid4())
        embedding = self.embed(normalized)

        self._collection.add(
            ids=[entry_id],
            embeddings=[embedding],
            documents=[normalized],
            metadatas=[
                {
                    "response": response,
                    "model_used": model_used,
                    "complexity": complexity,
                    "created_at": time.time(),
                }
            ],
        )
        return entry_id

    def clear(self) -> int:
        """Delete all cached entries and return the number of entries removed."""
        count = self._collection.count()
        if count > 0:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return count

    def stats(self) -> CacheStats:
        """Return summary statistics for this cache instance."""
        return CacheStats(
            total_entries=self._collection.count(),
            collection_name=self.collection_name,
            similarity_threshold=self.similarity_threshold,
            embedding_model=self.embedding_model_name,
        )


_default_cache: SemanticCache | None = None


def get_cache() -> SemanticCache:
    """Return the lazily-initialized default ``SemanticCache`` singleton."""
    global _default_cache
    if _default_cache is None:
        _default_cache = SemanticCache()
    return _default_cache
