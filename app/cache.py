# Semantic cache: remembers past query/answer pairs in ChromaDB and returns an
# old answer when a new query means roughly the same thing (embedding similarity).
from __future__ import annotations

import time
import uuid
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import CacheLookupResult, CacheStats

# Marker for "argument not passed". I can't use None here because
# persist_dir=None already means "run in memory only".
_UNSET = object()


@lru_cache(maxsize=None)
def _get_embedder(model_name: str) -> SentenceTransformer:
    # Loading the model takes a few seconds, so load each one only once.
    return SentenceTransformer(model_name)


def _normalize(text: str) -> str:
    # Collapse extra spaces/newlines so "hello   world" and "hello world"
    # produce the same embedding and the same stored text.
    return " ".join(text.split())


class SemanticCache:
    def __init__(
        self,
        collection_name: str | None = None,
        similarity_threshold: float | None = None,
        embedding_model: str | None = None,
        persist_dir: str | None | object = _UNSET,
    ) -> None:
        self.collection_name = collection_name or settings.cache_collection_name
        self.embedding_model_name = embedding_model or settings.embedding_model

        # `is None` check instead of `or`, so a threshold of 0.0 is still respected.
        self.similarity_threshold = (
            settings.cache_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )

        self.persist_dir = (
            settings.chroma_persist_dir if persist_dir is _UNSET else persist_dir
        )

        self._embedder = _get_embedder(self.embedding_model_name)

        # Tests pass persist_dir=None to get a throwaway in-memory cache.
        if self.persist_dir:
            self._client: chromadb.ClientAPI = chromadb.PersistentClient(
                path=str(self.persist_dir)
            )
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._open_collection()

    def _open_collection(self):
        # "cosine" tells Chroma to rank by cosine distance, which is
        # what lookup() converts into a similarity score.
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed(self, text: str) -> list[float]:
        # Normalized vectors make cosine distance behave consistently.
        vector = self._embedder.encode(_normalize(text), normalize_embeddings=True)
        return vector.tolist()

    def lookup(
        self,
        query: str,
        threshold: float | None = None,
    ) -> CacheLookupResult | None:
        """Return the closest stored answer if it is similar enough, else None."""
        # Nothing stored yet, so skip the embedding work entirely.
        if self._collection.count() == 0:
            return None

        min_similarity = self.similarity_threshold if threshold is None else threshold

        results = self._collection.query(
            query_embeddings=[self.embed(query)],
            n_results=1,  # only the best match matters
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns one list per query. We sent one query, so take index 0.
        distances = (results.get("distances") or [[]])[0]
        if not distances:
            return None

        # Chroma gives cosine *distance* (0 = identical), so flip it to similarity.
        # The clamp guards against tiny float errors pushing it past 1.0.
        similarity = round(max(-1.0, min(1.0, 1.0 - float(distances[0]))), 4)
        if similarity < min_similarity:
            return None

        matched_query = results["documents"][0][0]
        meta = results["metadatas"][0][0] or {}

        return CacheLookupResult(
            matched_query=str(matched_query),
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
    ) -> str | None:
        """Save a query/answer pair.
