"""Centralised configuration loaded from environment / .env file."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings — values come from env vars or .env file."""

    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # Model names (must be pulled in Ollama)
    simple_model: str = "qwen2.5:0.5b"
    complex_model: str = "qwen2.5:3b"

    # Semantic cache
    cache_similarity_threshold: float = 0.85
    cache_collection_name: str = "query_cache"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./chroma_data"

    # Complexity router
    complexity_word_threshold: int = 20
    complexity_keywords: str = (
        "explain,compare,analyze,evaluate,discuss,why,"
        "how does,what are the differences,pros and cons,trade-offs"
    )

    # Simulated cloud-equivalent pricing (USD per 1M tokens)
    simple_input_cost_per_1m: float = 0.15
    simple_output_cost_per_1m: float = 0.60
    complex_input_cost_per_1m: float = 2.50
    complex_output_cost_per_1m: float = 10.00

    # Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def complexity_keyword_list(self) -> list[str]:
        """Return complexity keywords as a list."""
        return [k.strip().lower() for k in self.complexity_keywords.split(",")]


# Singleton — import this wherever you need config
settings = Settings()
