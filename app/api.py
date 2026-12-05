#python cannot directly call for the ollama it will send request through fastapi using http and the fastapi will call the oruter
#uvicorn willimport this objects and runs it in the server application 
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

#GET is our status endpoint for the query
#it does not check the ollama dependency if it is working or not its just check model name and fastapi is responding or not 
#for betterment we will further check for health status
@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "simple_model": settings.simple_model,
        "complex_model": settings.complex_model,
    }

#POST is our primary endpoint for the query
@app.post("/query", response_model=QueryResponse)
def submit_query(request: QueryRequest) -> QueryResponse:
    return route_and_answer(
        query=request.query,
        use_cache=request.use_cache,
        force_model=request.force_model,
    )

#CostTracker statistics.
#SemanticCache statistics.
@app.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    return StatsResponse(
        tracker=get_tracker().stats(),
        cache=get_cache().stats(),
    )


@app.get("/history", response_model=list[RequestLogEntry])
def get_history(limit: int = Query(default=50, ge=1, le=500)) -> list[RequestLogEntry]:
    return get_tracker().history(limit=limit)


@app.post("/stats/reset")
def reset_stats() -> dict[str, str]:
    get_tracker().reset()
    return {"status": "reset"}

#to delete the cache values obviously
@app.delete("/cache")
def clear_cache() -> dict[str, int]:
    cleared = get_cache().clear()
    return {"cleared_entries": cleared}


@app.get("/models", response_model=list[ModelInfo])
def get_models() -> list[ModelInfo]:
    return list_models()


@app.get("/config", response_model=ConfigResponse)
def get_config() -> ConfigResponse:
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
    if payload.cache_similarity_threshold is not None:
        settings.cache_similarity_threshold = payload.cache_similarity_threshold
        get_cache().similarity_threshold = payload.cache_similarity_threshold

    if payload.complexity_word_threshold is not None:
        settings.complexity_word_threshold = payload.complexity_word_threshold

    return get_config()
