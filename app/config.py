from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):


    # Local Ollama server
    ollama_base_url: str = "http://localhost:11434"

    # Models used for routing (small for simple prompts, large for complex ones)
    simple_model: str = "qwen2.5:0.5b"
    complex_model: str = "qwen2.5:3b"



    # Cache hit needs cosine similarity >= this. Tune by testing near-miss pairs.
    cache_similarity_threshold: float = 0.85
    cache_collection_name: str = "query_cache"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./chroma_data"


    complexity_word_threshold: int = 20
    complexity_keywords: str = (
        "explain,compare,analyze,evaluate,discuss,why,"
        "how does,what are the differences,pros and cons,trade-offs"
    )

    # (similar to gpt-4o-mini for simple, gpt-4o for complex) used only to
    # estimate relative savings.
    simple_input_cost_per_1m: float = 0.15
    simple_output_cost_per_1m: float = 0.60
    complex_input_cost_per_1m: float = 2.50
    complex_output_cost_per_1m: float = 10.00


    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def complexity_keyword_list(self) -> list[str]:
        return [k.strip().lower() for k in self.complexity_keywords.split(",")]


settings = Settings()
