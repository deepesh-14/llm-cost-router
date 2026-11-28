"""Tests for the semantic cache module (Stage 3)."""

from __future__ import annotations

import uuid

from app.cache import SemanticCache, cosine_similarity
from app.schemas import CacheLookupResult, CacheStats


def make_ephemeral_cache(threshold: float = 0.85) -> SemanticCache:
    """Create an isolated in-memory SemanticCache with a unique collection."""
    return SemanticCache(
        collection_name=f"test_cache_{uuid.uuid4().hex}",
        similarity_threshold=threshold,
        persist_dir=None,
    )


def test_cosine_similarity_math():
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-5
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-5
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_empty_cache_returns_none():
    cache = make_ephemeral_cache()
    assert cache.lookup("What is Python?") is None
    stats = cache.stats()
    assert isinstance(stats, CacheStats)
    assert stats.total_entries == 0


def test_exact_and_semantic_cache_hit():
    cache = make_ephemeral_cache(threshold=0.80)
    cache.store(
        query="What is machine learning?",
        response="Machine learning is a subset of AI that learns patterns from data.",
        model_used="qwen2.5:0.5b",
        complexity="simple",
    )

    # Exact match
    exact_hit = cache.lookup("What is machine learning?")
    assert isinstance(exact_hit, CacheLookupResult)
    assert exact_hit.similarity >= 0.99
    assert "subset of AI" in exact_hit.response
    assert exact_hit.model_used == "qwen2.5:0.5b"

    # Semantically similar paraphrase
    semantic_hit = cache.lookup("Explain what machine learning is")
    assert semantic_hit is not None
    assert semantic_hit.similarity >= 0.80
    assert semantic_hit.matched_query == "What is machine learning?"


def test_unrelated_query_is_cache_miss():
    cache = make_ephemeral_cache(threshold=0.85)
    cache.store(
        query="What is machine learning?",
        response="Machine learning is a subset of AI.",
        model_used="qwen2.5:0.5b",
    )

    miss = cache.lookup("How do I bake a chocolate cake?")
    assert miss is None


def test_threshold_override_and_clear():
    cache = make_ephemeral_cache(threshold=0.99)
    cache.store(
        query="What is the capital of France?",
        response="Paris.",
        model_used="qwen2.5:0.5b",
    )

    # Strict threshold misses paraphrase
    assert cache.lookup("Tell me France's capital city") is None

    # Relaxed per-call threshold hits
    hit = cache.lookup("Tell me France's capital city", threshold=0.70)
    assert hit is not None
    assert hit.response == "Paris."

    # Clear removes entries
    removed = cache.clear()
    assert removed == 1
    assert cache.stats().total_entries == 0
    assert cache.lookup("What is the capital of France?", threshold=0.50) is None
