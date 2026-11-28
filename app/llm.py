"""LLM integration — thin wrappers around Ollama models via LangChain."""

from __future__ import annotations

from langchain_ollama import OllamaLLM

from app.config import settings


def get_llm(model_name: str) -> OllamaLLM:
    """Return a LangChain LLM instance for the given Ollama model."""
    return OllamaLLM(
        model=model_name,
        base_url=settings.ollama_base_url,
    )


# Pre-configured instances for convenience
simple_llm = get_llm(settings.simple_model)
complex_llm = get_llm(settings.complex_model)
