"""Entry point — quick sanity check that the router project loads."""

from app.config import settings


def main() -> None:
    print("╔══════════════════════════════════════════╗")
    print("║   Cost-Aware LLM Router — Stage 1 ✓     ║")
    print("╠══════════════════════════════════════════╣")
    print(f"║  Ollama URL   : {settings.ollama_base_url:<24}║")
    print(f"║  Simple model : {settings.simple_model:<24}║")
    print(f"║  Complex model: {settings.complex_model:<24}║")
    print(f"║  Cache thresh : {settings.cache_similarity_threshold:<24}║")
    print("╚══════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
