"""Stage 3 — Interactive demo: Semantic Caching (cache hit vs. cache miss)."""

from __future__ import annotations

import textwrap
import time

from app.cache import SemanticCache
from app.config import settings
from app.llm import generate_response
from app.schemas import QueryResponse


DEMO_SEQUENCE = [
    "What is machine learning?",
    "Explain what machine learning is",          # Semantically similar -> HIT
    "What is the capital of France?",            # Different topic -> MISS
    "Tell me the capital city of France",        # Semantically similar -> HIT
]


def print_divider(char: str = "─", width: int = 70) -> None:
    print(char * width)


def query_with_cache(query: str, cache: SemanticCache) -> QueryResponse:
    """Check semantic cache first; on miss, call LLM and store the result."""
    start = time.perf_counter()
    hit = cache.lookup(query)

    if hit is not None:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return QueryResponse(
            query=query,
            response=hit.response,
            model_used=hit.model_used,
            response_time_ms=round(elapsed_ms, 2),
            cache_hit=True,
            similarity_score=hit.similarity,
            matched_query=hit.matched_query,
            complexity=hit.complexity,
        )

    result = generate_response(query=query, model_name=settings.simple_model)
    cache.store(
        query=query,
        response=result.response,
        model_used=result.model_used,
        complexity=result.complexity,
    )
    return result


def run_demo() -> None:
    """Demonstrate semantic cache misses and hits."""
    print()
    print_divider("═")
    print("  🚀  Cost-Aware LLM Router — Stage 3: Semantic Caching Demo")
    print_divider("═")

    cache = SemanticCache(persist_dir=None)  # Clean in-memory cache for demo
    print(f"\n📦 Embedding model : {cache.embedding_model_name}")
    print(f"🎯 Hit threshold   : {cache.similarity_threshold}")
    print(f"🤖 Fallback model  : {settings.simple_model}\n")

    for i, query in enumerate(DEMO_SEQUENCE, start=1):
        print_divider()
        print(f"📝 Query #{i}: {query}")
        res = query_with_cache(query, cache)

        if res.cache_hit:
            print(
                f"  ⚡ CACHE HIT  | similarity={res.similarity_score:.4f} "
                f"| matched=\"{res.matched_query}\""
            )
        else:
            print(f"  🔄 CACHE MISS | called {res.model_used} and cached result")

        wrapped = textwrap.fill(
            res.response[:300],
            width=66,
            initial_indent="     ",
            subsequent_indent="     ",
        )
        print(wrapped)
        print(f"     ⏱  {res.response_time_ms:,.2f} ms")
        print()

    stats = cache.stats()
    print_divider("═")
    print(f"  ✅  Stage 3 complete — {stats.total_entries} unique entries cached!")
    print_divider("═")
    print()


if __name__ == "__main__":
    run_demo()
