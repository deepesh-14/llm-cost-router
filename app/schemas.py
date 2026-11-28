"""Pydantic schemas for requests, responses, and internal data transfer."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming user query."""

    query: str = Field(..., min_length=1, description="The user's question or prompt")
    use_cache: bool = Field(default=True, description="Whether to check/store semantic cache")
    force_model: str | None = Field(
        default=None, description="Optional model override (bypasses complexity router)"
    )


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
    complexity: str = Field(
        default="unknown", description="Assessed query complexity (simple/complex)"
    )
    routing_reason: str | None = Field(
        default=None, description="Human-readable explanation of the routing/cache decision"
    )
    estimated_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Estimated inference cost in USD ($0 on cache hit)"
    )
    cost_saved_usd: float = Field(
        default=0.0, ge=0.0, description="Estimated savings vs. always using the complex model"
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


class RequestLogEntry(BaseModel):
    """Recorded metrics for a single processed query."""

    timestamp: float
    query: str
    model_used: str
    complexity: str
    cache_hit: bool
    similarity_score: float | None = None
    response_time_ms: float
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    cost_saved_usd: float = 0.0


class TrackerStats(BaseModel):
    """Aggregate cost, latency, routing, and cache performance metrics."""

    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    simple_routed: int = 0
    complex_routed: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    total_saved_usd: float = 0.0
    savings_pct: float = 0.0
    avg_latency_ms: float = 0.0
    avg_cache_hit_latency_ms: float = 0.0
    avg_llm_latency_ms: float = 0.0


class StatsResponse(BaseModel):
    """Combined tracker and semantic cache statistics."""

    tracker: TrackerStats
    cache: CacheStats


class ConfigResponse(BaseModel):
    """Current runtime router and cache configuration."""

    simple_model: str
    complex_model: str
    embedding_model: str
    cache_similarity_threshold: float
    complexity_word_threshold: int
    complexity_keywords: list[str]


class ConfigUpdateRequest(BaseModel):
    """Fields that can be tuned at runtime."""

    cache_similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    complexity_word_threshold: int | None = Field(default=None, ge=1, le=500)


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
