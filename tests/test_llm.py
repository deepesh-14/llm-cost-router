import pytest

from app.config import settings
from app.llm import generate_response, list_models
from app.schemas import ModelInfo, QueryResponse


def test_list_models_returns_two():
    models = list_models()
    assert len(models) == 2
    roles = {m.role for m in models}
    assert roles == {"simple", "complex"}


def test_model_info_schema():
    models = list_models()
    for m in models:
        assert isinstance(m, ModelInfo)
        assert m.name


@pytest.mark.slow
def test_simple_model_generates_response():
    result = generate_response("What is 2 + 2?", model_name=settings.simple_model)
    assert isinstance(result, QueryResponse)
    assert result.response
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
