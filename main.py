"""Stage 4 — Interactive demo: Semantic Cache + Intelligent Model Routing."""

from __future__ import annotations

import textwrap

from app.cache import SemanticCache
from app.router import route_and_answer

DEMO_QUERIES = [
    "What is the capital of Japan?",
    "Compare supervised and unsupervised machine learning and explain their trade-offs.",
    "Compare supervised vs unsupervised machine learning and explain their trade-offs",  # Similar -> Cache HIT
    "What is 15 * 4?",
]


def print_divider(char: str = "─", width: int = 70) -> None:
    print(char * width)


def run_demo() -> None:
    """Demonstrate end-to-end cache lookup + complexity routing."""
    print()
    print_divider("═")
    print("  🚀  Cost-Aware LLM Router — Stage 4: Intelligent Model Routing")
    print_divider("═")
    print()

    cache = SemanticCache(persist_dir=None)

    for i, query in enumerate(DEMO_QUERIES, start=1):
        print_divider()
        print(f"📝 Query #{i}: {query}")
        res = route_and_answer(query, cache=cache, use_cache=True)

        badge = "⚡ CACHE HIT " if res.cache_hit else f"🧭 {res.complexity.upper():7s}"
        print(f"  {badge} | model={res.model_used} | ⏱ {res.response_time_ms:,.2f} ms")
        print(f"  💡 Reason: {res.routing_reason}")

        wrapped = textwrap.fill(
            res.response[:280],
            width=66,
            initial_indent="     ",
            subsequent_indent="     ",
        )
        print(wrapped)
        print()

    print_divider("═")
    print(f"  ✅  Stage 4 complete — {cache.stats().total_entries} cached entries!")
    print_divider("═")
    print()


if __name__ == "__main__":
    run_demo()
