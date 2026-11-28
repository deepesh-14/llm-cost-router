"""Smoke test — verify config loads and project imports work."""

from app.config import settings


def test_settings_defaults():
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.cache_similarity_threshold == 0.85
    assert isinstance(settings.complexity_keyword_list, list)
    assert "explain" in settings.complexity_keyword_list
