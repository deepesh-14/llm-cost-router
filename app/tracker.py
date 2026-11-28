"""Cost and latency tracker — records every inference call and computes savings.

This module provides:
- estimate_cost(): Calculate actual vs. baseline (always-complex) USD cost.
- CostTracker: Thread-safe in-memory tracker for latency, tokens, routing, and cost.
- get_tracker(): Return the default CostTracker singleton.
"""

from __future__ import annotations

import threading
import time

from app.config import settings
from app.schemas import QueryResponse, RequestLogEntry, TokenUsage, TrackerStats


def estimate_cost(
    model_used: str,
    token_usage: TokenUsage | None,
    cache_hit: bool,
) -> tuple[float, float]:
    """Return ``(actual_cost_usd, baseline_cost_usd)`` for a single request.

    Baseline cost assumes every query would have been sent to
    ``settings.complex_model`` without caching or routing.
    """
    prompt_tokens = token_usage.prompt_tokens if token_usage else 0
    completion_tokens = token_usage.completion_tokens if token_usage else 0

    baseline_cost = (
        (prompt_tokens / 1_000_000) * settings.complex_input_cost_per_1m
        + (completion_tokens / 1_000_000) * settings.complex_output_cost_per_1m
    )

    if cache_hit:
        return 0.0, baseline_cost

    if model_used == settings.simple_model:
        actual_cost = (
            (prompt_tokens / 1_000_000) * settings.simple_input_cost_per_1m
            + (completion_tokens / 1_000_000) * settings.simple_output_cost_per_1m
        )
    else:
        actual_cost = baseline_cost

    return actual_cost, baseline_cost


class CostTracker:
    """Thread-safe tracker for request metrics, latency, and cost savings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[RequestLogEntry] = []

    def record(self, response: QueryResponse) -> QueryResponse:
        """Compute cost/savings for *response*, log it, and return updated *response*."""
        actual_cost, baseline_cost = estimate_cost(
            model_used=response.model_used,
            token_usage=response.token_usage,
            cache_hit=response.cache_hit,
        )
        saved = max(0.0, baseline_cost - actual_cost)

        response.estimated_cost_usd = round(actual_cost, 8)
        response.cost_saved_usd = round(saved, 8)

        total_tokens = response.token_usage.total_tokens if response.token_usage else 0

        entry = RequestLogEntry(
            timestamp=time.time(),
            query=response.query,
            model_used=response.model_used,
            complexity=response.complexity,
            cache_hit=response.cache_hit,
            similarity_score=response.similarity_score,
            response_time_ms=response.response_time_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            baseline_cost_usd=round(baseline_cost, 8),
            cost_saved_usd=response.cost_saved_usd,
        )

        with self._lock:
            self._entries.append(entry)

        return response

    def stats(self) -> TrackerStats:
        """Return aggregate statistics across all recorded requests."""
        with self._lock:
            entries = list(self._entries)

        total = len(entries)
        if total == 0:
            return TrackerStats()

        cache_hits = sum(1 for e in entries if e.cache_hit)
        cache_misses = total - cache_hits
        simple_routed = sum(
            1 for e in entries if not e.cache_hit and e.model_used == settings.simple_model
        )
        complex_routed = sum(
            1 for e in entries if not e.cache_hit and e.model_used != settings.simple_model
        )

        total_tokens = sum(e.total_tokens for e in entries)
        total_cost = sum(e.estimated_cost_usd for e in entries)
        baseline_cost = sum(e.baseline_cost_usd for e in entries)
        total_saved = sum(e.cost_saved_usd for e in entries)
        savings_pct = (total_saved / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        avg_latency = sum(e.response_time_ms for e in entries) / total
        hit_latencies = [e.response_time_ms for e in entries if e.cache_hit]
        miss_latencies = [e.response_time_ms for e in entries if not e.cache_hit]

        return TrackerStats(
            total_requests=total,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            cache_hit_rate=round(cache_hits / total, 4),
            simple_routed=simple_routed,
            complex_routed=complex_routed,
            total_tokens=total_tokens,
            total_cost_usd=round(total_cost, 8),
            baseline_cost_usd=round(baseline_cost, 8),
            total_saved_usd=round(total_saved, 8),
            savings_pct=round(savings_pct, 2),
            avg_latency_ms=round(avg_latency, 2),
            avg_cache_hit_latency_ms=(
                round(sum(hit_latencies) / len(hit_latencies), 2) if hit_latencies else 0.0
            ),
            avg_llm_latency_ms=(
                round(sum(miss_latencies) / len(miss_latencies), 2) if miss_latencies else 0.0
            ),
        )

    def history(self, limit: int = 50) -> list[RequestLogEntry]:
        """Return the most recent *limit* recorded entries (newest first)."""
        with self._lock:
            return list(reversed(self._entries[-limit:]))

    def reset(self) -> None:
        """Clear all recorded request entries."""
        with self._lock:
            self._entries.clear()


_default_tracker: CostTracker | None = None


def get_tracker() -> CostTracker:
    """Return the lazily-initialized default ``CostTracker`` singleton."""
    global _default_tracker
    if _default_tracker is None:
        _default_tracker = CostTracker()
    return _default_tracker
