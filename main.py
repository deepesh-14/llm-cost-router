"""Stage 5 — Interactive demo: Cost & Latency Tracking Report."""

from __future__ import annotations

from app.cache import SemanticCache
from app.router import route_and_answer
from app.tracker import CostTracker

DEMO_QUERIES = [
    "What is the capital of France?",
    "What is the capital city of France?",  # Cache HIT
    "Compare REST and GraphQL APIs and explain their trade-offs.",
    "Compare REST vs GraphQL APIs and explain their trade-offs",  # Cache HIT
    "What is 9 * 12?",
]


def print_divider(char: str = "─", width: int = 70) -> None:
    print(char * width)


def run_demo() -> None:
    """Run a batch of queries and print a cost & latency summary report."""
    print()
    print_divider("═")
    print("  🚀  Cost-Aware LLM Router — Stage 5: Cost & Latency Tracking")
    print_divider("═")
    print()

    cache = SemanticCache(persist_dir=None)
    tracker = CostTracker()

    for i, query in enumerate(DEMO_QUERIES, start=1):
        res = route_and_answer(query, cache=cache, tracker=tracker)
        status = "⚡ HIT " if res.cache_hit else f"🧭 {res.complexity.upper():7s}"
        print(
            f"  #{i} {status} | {res.model_used:12s} | "
            f"{res.response_time_ms:8.2f} ms | "
            f"cost=${res.estimated_cost_usd:.6f} | saved=${res.cost_saved_usd:.6f}"
        )

    s = tracker.stats()
    print()
    print_divider("═")
    print("  📊  Aggregate Cost & Latency Report")
    print_divider("═")
    print(f"  Total requests        : {s.total_requests}")
    hit_pct = s.cache_hit_rate * 100
    print(f"  Cache hits / misses   : {s.cache_hits} / {s.cache_misses} ({hit_pct:.1f}% hit rate)")
    print(f"  Simple / Complex calls: {s.simple_routed} / {s.complex_routed}")
    print(f"  Avg latency (overall) : {s.avg_latency_ms:,.2f} ms")
    print(f"  Avg cache-hit latency : {s.avg_cache_hit_latency_ms:,.2f} ms")
    print(f"  Avg LLM latency       : {s.avg_llm_latency_ms:,.2f} ms")
    print(f"  Actual cost (est.)    : ${s.total_cost_usd:.6f}")
    print(f"  Baseline cost (all 3B): ${s.baseline_cost_usd:.6f}")
    print(f"  Total saved           : ${s.total_saved_usd:.6f} ({s.savings_pct:.1f}%)")
    print_divider("═")
    print()


if __name__ == "__main__":
    run_demo()
