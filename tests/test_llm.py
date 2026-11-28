"""Tests for the LLM service layer (Stage 2).

These tests hit the live Ollama server, so they are marked slow.
Run with:  uv run pytest tests/ -v
Skip slow: uv run pytest tests/ -v -m "not slow"
"""

import pytest

from app.llm import generate_response, list_models
from app.schemas import QueryResponse, ModelInfo
from app.config import settings


# ---------------------------------------------------------------------------
# Unit tests (no network)
# ---------------------------------------------------------------------------

def test_list_models_returns_two():
    models = list_models()
    assert len(models) == 2
    roles = {m.role for m in models}
    assert roles == {"simple", "complex"}


def test_model_info_schema():
    models = list_models()
    for m in models:
        assert isinstance(m, ModelInfo)
        assert m.name  # non-empty


# ---------------------------------------------------------------------------
# Integration tests (require Ollama running)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_simple_model_generates_response():
    result = generate_response("What is 2 + 2?", model_name=settings.simple_model)
    assert isinstance(result, QueryResponse)
    assert result.response  # non-empty
    assert result.model_used == settings.simple_model
    assert result.response_time_ms > 0
    assert result.cache_hit is False


@pytest.mark.slow
def test_complex_model_generates_response():
    result = generate_response(
        "What is photosynthesis?", model_name=settings.complex_model
    )
    assert isinstance(result, QueryResponse)
    assert result.response
    assert result.model_used == settings.complex_model
    assert result.token_usage is not None
    assert result.token_usage.total_tokens > 0
