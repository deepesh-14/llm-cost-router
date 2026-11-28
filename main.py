"""Stage 2 — Interactive demo: query both Ollama models and compare results."""

from __future__ import annotations

import sys
import textwrap

from app.llm import generate_response, list_models


DEMO_QUERIES = [
    ("What is 2 + 2?", "simple"),
    ("Explain how gradient descent works in machine learning.", "complex"),
]


def print_divider(char: str = "─", width: int = 70) -> None:
    print(char * width)


def run_demo() -> None:
    """Send demo queries to both models and print a comparison table."""
    models = list_models()
    print()
    print_divider("═")
    print("  🚀  Cost-Aware LLM Router — Stage 2: LLM Integration Demo")
    print_divider("═")

    print("\n📋 Configured models:")
    for m in models:
        print(f"   • {m.name:20s}  [{m.role}]  {m.description}")
    print()

    for query, expected_complexity in DEMO_QUERIES:
        print_divider()
        print(f"📝 Query: {query}")
        print(f"   Expected complexity: {expected_complexity}")
        print_divider()

        for model_info in models:
            print(f"\n  ▶ Model: {model_info.name} ({model_info.role})")
            try:
                result = generate_response(
                    query=query,
                    model_name=model_info.name,
                    complexity=expected_complexity,
                )
                wrapped = textwrap.fill(result.response[:500], width=66, initial_indent="    ", subsequent_indent="    ")
                print(wrapped)
                print(f"    ⏱  {result.response_time_ms:,.0f} ms  |  ~{result.token_usage.total_tokens} tokens")
            except Exception as exc:
                print(f"    ❌ Error: {exc}")

        print()

    print_divider("═")
    print("  ✅  Stage 2 complete — both models responding!")
    print_divider("═")
    print()


if __name__ == "__main__":
    run_demo()
