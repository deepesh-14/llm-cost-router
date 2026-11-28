"""Tests for the cost & latency tracker module (Stage 5)."""

from __future__ import annotations

import uuid
from unittest.mock import patch

from app.cache import SemanticCache
from app.config import settings
from app.router import route_and_answer
from app.schemas import QueryResponse, TokenUsage
from app.tracker import CostTracker, estimate_cost


def test_estimate_cost_cache_hit_is_free():
    tokens = TokenUsage(prompt_tokens=100, completion_tokens=200, total_tokens=300)
    actual, baseline = estimate_cost(settings.complex_model, tokens, cache_hit=True)
    assert actual == 0.0
    assert baseline > 0.0


def test_estimate_cost_simple_cheaper_than_complex():
    tokens = TokenUsage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
    simple_actual, simple_baseline = estimate_cost(
        settings.simple_model, tokens, cache_hit=False
    )
    complex_actual, complex_baseline = estimate_cost(
        settings.complex_model, tokens, cache_hit=False
    )
    assert simple_actual < simple_baseline
    assert complex_actual == complex_baseline


def test_tracker_record_stats_and_reset():
    tracker = CostTracker()

    r1 = QueryResponse(
        query="What is 2+2?",
        response="4",
        model_used=settings.simple_model,
        response_time_ms=100.0,
        cache_hit=False,
        complexity="simple",
        token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    r2 = QueryResponse(
        query="What is 2 plus 2?",
        response="4",
        model_used=settings.simple_model,
        response_time_ms=5.0,
        cache_hit=True,
        complexity="simple",
        token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    tracker.record(r1)
    tracker.record(r2)

    stats = tracker.stats()
    assert stats.total_requests == 2
    assert stats.cache_hits == 1
    assert stats.cache_misses == 1
    assert stats.cache_hit_rate == 0.5
    assert stats.simple_routed == 1
    assert stats.complex_routed == 0
    assert stats.total_saved_usd > 0
    assert stats.savings_pct > 0
    assert stats.avg_cache_hit_latency_ms == 5.0
    assert stats.avg_llm_latency_ms == 100.0

    hist = tracker.history(limit=10)
    assert len(hist) == 2
    assert hist[0].query == "What is 2 plus 2?"  # newest first

    tracker.reset()
    assert tracker.stats().total_requests == 0


def test_route_and_answer_records_tracker():
    cache = SemanticCache(
        collection_name=f"test_tracker_{uuid.uuid4().hex}",
        similarity_threshold=0.80,
        persist_dir=None,
    )
    tracker = CostTracker()

    fake_response = QueryResponse(
        query="What is Python?",
        response="Python is a programming language.",
        model_used=settings.simple_model,
        response_time_ms=120.0,
        cache_hit=False,
        complexity="simple",
        token_usage=TokenUsage(prompt_tokens=40, completion_tokens=80, total_tokens=120),
    )

    with patch("app.router.generate_response", return_value=fake_response):
        first = route_and_answer("What is Python?", cache=cache, tracker=tracker)
        second = route_and_answer("What is Python?", cache=cache, tracker=tracker)

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.estimated_cost_usd == 0.0
    assert second.cost_saved_usd > 0.0

    stats = tracker.stats()
    assert stats.total_requests == 2
    assert stats.cache_hits == 1
