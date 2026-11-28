"""Pydantic schemas for requests, responses, and internal data transfer."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming user query."""

    query: str = Field(..., min_length=1, description="The user's question or prompt")


class QueryResponse(BaseModel):
    """Full response returned to the caller."""

    query: str = Field(..., description="Original query")
    response: str = Field(..., description="LLM-generated answer")
    model_used: str = Field(..., description="Which Ollama model handled the query")
    response_time_ms: float = Field(..., description="End-to-end latency in milliseconds")
    cache_hit: bool = Field(default=False, description="Whether the answer came from cache")
    similarity_score: float | None = Field(
        default=None, description="Cosine similarity score on cache hit"
    )
    matched_query: str | None = Field(
        default=None, description="The cached query that matched on a cache hit"
    )
    complexity: str = Field(default="unknown", description="Assessed query complexity (simple/complex)")
    routing_reason: str | None = Field(
        default=None, description="Human-readable explanation of the routing/cache decision"
    )
    token_usage: TokenUsage | None = Field(default=None, description="Token counts if available")


class RoutingDecision(BaseModel):
    """Result of classifying a query's complexity and choosing a model."""

    complexity: str = Field(..., description="'simple' or 'complex'")
    selected_model: str = Field(..., description="Target Ollama model name")
    word_count: int = Field(..., ge=0)
    matched_keywords: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class CacheLookupResult(BaseModel):
    """Result returned when a semantic cache hit occurs."""

    matched_query: str
    response: str
    model_used: str
    complexity: str = "unknown"
    similarity: float = Field(..., ge=-1.0, le=1.0)


class CacheStats(BaseModel):
    """Summary statistics for the semantic cache."""

    total_entries: int = Field(default=0, ge=0)
    collection_name: str
    similarity_threshold: float
    embedding_model: str


class TokenUsage(BaseModel):
    """Token usage statistics for a single inference call."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ModelInfo(BaseModel):
    """Metadata about an available model."""

    name: str
    role: str = Field(..., description="'simple' or 'complex'")
    description: str = ""
