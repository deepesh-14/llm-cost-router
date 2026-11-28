"""FastAPI application — REST endpoints for the Cost-Aware LLM Router."""

from __future__ import annotations

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from app.cache import get_cache
from app.config import settings
from app.llm import list_models
from app.router import route_and_answer
from app.schemas import (
    ConfigResponse,
    ConfigUpdateRequest,
    ModelInfo,
    QueryRequest,
    QueryResponse,
    RequestLogEntry,
    StatsResponse,
)
from app.tracker import get_tracker

app = FastAPI(
    title="Cost-Aware LLM Router",
    version="0.1.0",
    description=(
        "REST API for Semantic Caching, Intelligent Model Routing, "
        "and Cost/Latency Optimization."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness and configuration health check."""
    return {
        "status": "ok",
        "simple_model": settings.simple_model,
        "complex_model": settings.complex_model,
    }


@app.post("/query", response_model=QueryResponse)
def submit_query(request: QueryRequest) -> QueryResponse:
    """Route a user query through the semantic cache and complexity router."""
    return route_and_answer(
        query=request.query,
        use_cache=request.use_cache,
        force_model=request.force_model,
    )


@app.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    """Return aggregate cost, latency, routing, and cache statistics."""
    return StatsResponse(
        tracker=get_tracker().stats(),
        cache=get_cache().stats(),
    )


@app.get("/history", response_model=list[RequestLogEntry])
def get_history(limit: int = Query(default=50, ge=1, le=500)) -> list[RequestLogEntry]:
    """Return recent query log entries (newest first)."""
    return get_tracker().history(limit=limit)


@app.post("/stats/reset")
def reset_stats() -> dict[str, str]:
    """Clear recorded request metrics and history."""
    get_tracker().reset()
    return {"status": "reset"}


@app.delete("/cache")
def clear_cache() -> dict[str, int]:
    """Clear all entries from the semantic cache."""
    cleared = get_cache().clear()
    return {"cleared_entries": cleared}


@app.get("/models", response_model=list[ModelInfo])
def get_models() -> list[ModelInfo]:
    """List the configured simple and complex LLM models."""
    return list_models()


@app.get("/config", response_model=ConfigResponse)
def get_config() -> ConfigResponse:
    """Return current router and semantic cache configuration."""
    return ConfigResponse(
        simple_model=settings.simple_model,
        complex_model=settings.complex_model,
        embedding_model=settings.embedding_model,
        cache_similarity_threshold=get_cache().similarity_threshold,
        complexity_word_threshold=settings.complexity_word_threshold,
        complexity_keywords=settings.complexity_keyword_list,
    )


@app.patch("/config", response_model=ConfigResponse)
def update_config(payload: ConfigUpdateRequest) -> ConfigResponse:
    """Update tunable router/cache thresholds at runtime."""
    if payload.cache_similarity_threshold is not None:
        settings.cache_similarity_threshold = payload.cache_similarity_threshold
        get_cache().similarity_threshold = payload.cache_similarity_threshold

    if payload.complexity_word_threshold is not None:
        settings.complexity_word_threshold = payload.complexity_word_threshold

    return get_config()
