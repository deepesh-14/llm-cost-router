"""Tests for the query complexity router (Stage 4)."""

from __future__ import annotations

import uuid
from unittest.mock import patch

from app.cache import SemanticCache
from app.config import settings
from app.router import classify_complexity, route_and_answer
from app.schemas import QueryResponse, RoutingDecision, TokenUsage


def test_simple_query_classification():
    decision = classify_complexity("What is the capital of France?")
    assert isinstance(decision, RoutingDecision)
    assert decision.complexity == "simple"
    assert decision.selected_model == settings.simple_model
    assert decision.matched_keywords == []


def test_keyword_triggers_complex_model():
    decision = classify_complexity("Explain quantum computing")
    assert decision.complexity == "complex"
    assert decision.selected_model == settings.complex_model
    assert "explain" in decision.matched_keywords


def test_word_count_triggers_complex_model():
    long_query = " ".join(["word"] * (settings.complexity_word_threshold + 2))
    decision = classify_complexity(long_query)
    assert decision.complexity == "complex"
    assert decision.selected_model == settings.complex_model
    assert any("word count" in r for r in decision.reasons)


def test_multipart_question_triggers_complex_model():
    decision = classify_complexity("Who wrote Hamlet? When was it published?")
    assert decision.complexity == "complex"
    assert any("multi-part" in r for r in decision.reasons)


def test_route_and_answer_uses_cache_on_hit():
    cache = SemanticCache(
        collection_name=f"test_router_{uuid.uuid4().hex}",
        similarity_threshold=0.80,
        persist_dir=None,
    )

    fake_response = QueryResponse(
        query="Compare SQL and NoSQL databases",
        response="SQL is relational; NoSQL is non-relational.",
        model_used=settings.complex_model,
        response_time_ms=1500.0,
        cache_hit=False,
        complexity="complex",
        token_usage=TokenUsage(prompt_tokens=8, completion_tokens=10, total_tokens=18),
    )

    with patch("app.router.generate_response", return_value=fake_response) as mock_gen:
        # First call -> miss -> calls generate_response with complex_model
        first = route_and_answer("Compare SQL and NoSQL databases", cache=cache)
        assert first.cache_hit is False
        assert first.model_used == settings.complex_model
        assert mock_gen.call_count == 1

        # Similar query -> hit -> does NOT call generate_response
        second = route_and_answer("Compare SQL vs NoSQL databases", cache=cache)
        assert second.cache_hit is True
        assert second.similarity_score is not None and second.similarity_score >= 0.80
        assert mock_gen.call_count == 1
