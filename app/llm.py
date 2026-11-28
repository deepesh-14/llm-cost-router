"""LLM integration — service layer for querying Ollama models via LangChain.

This module provides:
- get_llm(): Factory to create LangChain OllamaLLM instances.
- generate_response(): Send a query to a specific model and get a timed response.
- list_models(): Return info about the configured simple/complex models.
"""

from __future__ import annotations

import time

from langchain_ollama import OllamaLLM

from app.config import settings
from app.schemas import ModelInfo, QueryResponse, TokenUsage


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def get_llm(model_name: str) -> OllamaLLM:
    """Return a LangChain LLM instance for the given Ollama model."""
    return OllamaLLM(
        model=model_name,
        base_url=settings.ollama_base_url,
    )


# Pre-built instances — importable for convenience
simple_llm = get_llm(settings.simple_model)
complex_llm = get_llm(settings.complex_model)


# ---------------------------------------------------------------------------
# Core generation
# ---------------------------------------------------------------------------

def generate_response(
    query: str,
    model_name: str | None = None,
    complexity: str = "unknown",
) -> QueryResponse:
    """Send *query* to the specified (or default simple) model and return a
    fully-populated ``QueryResponse`` including timing information.

    Parameters
    ----------
    query:
        The user's question.
    model_name:
        Ollama model identifier.  Falls back to ``settings.simple_model``.
    complexity:
        Label attached to the response for tracking purposes.

    Returns
    -------
    QueryResponse
    """
    if model_name is None:
        model_name = settings.simple_model

    llm = get_llm(model_name)

    start = time.perf_counter()
    raw_response: str = llm.invoke(query)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Ollama doesn't expose token counts through LangChain's invoke() by
    # default; we estimate from character length (≈4 chars/token is a rough
    # English heuristic).  Stages 5+ will refine this.
    est_prompt_tokens = max(1, len(query) // 4)
    est_completion_tokens = max(1, len(raw_response) // 4)

    return QueryResponse(
        query=query,
        response=raw_response.strip(),
        model_used=model_name,
        response_time_ms=round(elapsed_ms, 2),
        cache_hit=False,
        complexity=complexity,
        token_usage=TokenUsage(
            prompt_tokens=est_prompt_tokens,
            completion_tokens=est_completion_tokens,
            total_tokens=est_prompt_tokens + est_completion_tokens,
        ),
    )


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------

def list_models() -> list[ModelInfo]:
    """Return metadata about the two configured models."""
    return [
        ModelInfo(
            name=settings.simple_model,
            role="simple",
            description="Lightweight model for straightforward queries (low cost, fast)",
        ),
        ModelInfo(
            name=settings.complex_model,
            role="complex",
            description="Capable model for nuanced or multi-step queries (higher quality)",
        ),
    ]
