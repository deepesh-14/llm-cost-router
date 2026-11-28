"""Tests for the FastAPI REST endpoints (Stage 6)."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.cache import SemanticCache
from app.config import settings
from app.schemas import QueryResponse, TokenUsage
from app.tracker import CostTracker


@pytest.fixture()
def isolated_client():
    """Provide a TestClient backed by an ephemeral cache and fresh tracker."""
    cache = SemanticCache(
        collection_name=f"test_api_{uuid.uuid4().hex}",
        similarity_threshold=0.85,
        persist_dir=None,
    )
    tracker = CostTracker()

    with (
        patch("app.api.get_cache", return_value=cache),
        patch("app.api.get_tracker", return_value=tracker),
        patch("app.router.get_cache", return_value=cache),
        patch("app.router.get_tracker", return_value=tracker),
    ):
        yield TestClient(app)


def test_health_and_models(isolated_client: TestClient):
    health = isolated_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models = isolated_client.get("/models")
    assert models.status_code == 200
    assert len(models.json()) == 2


def test_query_endpoint_caches_and_tracks_stats(isolated_client: TestClient):
    fake_resp = QueryResponse(
        query="What is FastAPI?",
        response="FastAPI is a modern Python web framework.",
        model_used=settings.simple_model,
        response_time_ms=85.0,
        cache_hit=False,
        complexity="simple",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=10, total_tokens=15),
    )

    with patch("app.router.generate_response", return_value=fake_resp) as mock_gen:
        first = isolated_client.post("/query", json={"query": "What is FastAPI?"})
        assert first.status_code == 200
        assert first.json()["cache_hit"] is False
        assert mock_gen.call_count == 1

        second = isolated_client.post("/query", json={"query": "What is FastAPI?"})
        assert second.status_code == 200
        assert second.json()["cache_hit"] is True
        assert mock_gen.call_count == 1

    stats = isolated_client.get("/stats")
    assert stats.status_code == 200
    data = stats.json()
    assert data["tracker"]["total_requests"] == 2
    assert data["tracker"]["cache_hits"] == 1
    assert data["cache"]["total_entries"] == 1

    history = isolated_client.get("/history?limit=10")
    assert history.status_code == 200
    assert len(history.json()) == 2


def test_config_update_and_clear_cache(isolated_client: TestClient):
    orig_word_thresh = settings.complexity_word_threshold
    orig_sim_thresh = settings.cache_similarity_threshold
    try:
        patch_res = isolated_client.patch(
            "/config",
            json={"cache_similarity_threshold": 0.9, "complexity_word_threshold": 25},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["cache_similarity_threshold"] == 0.9
        assert patch_res.json()["complexity_word_threshold"] == 25

        clear_res = isolated_client.delete("/cache")
        assert clear_res.status_code == 200
        assert clear_res.json()["cleared_entries"] == 0

        reset_res = isolated_client.post("/stats/reset")
        assert reset_res.status_code == 200
        assert reset_res.json()["status"] == "reset"
    finally:
        settings.complexity_word_threshold = orig_word_thresh
        settings.cache_similarity_threshold = orig_sim_thresh


def test_query_validation_rejects_empty_string(isolated_client: TestClient):
    res = isolated_client.post("/query", json={"query": ""})
    assert res.status_code == 422
