from __future__ import annotations

import time

from langchain_ollama import OllamaLLM

from app.config import settings
from app.schemas import ModelInfo, QueryResponse, TokenUsage


def get_llm(model_name: str) -> OllamaLLM: #getting the model name and working further for it 
    return OllamaLLM(
        model=model_name,
        base_url=settings.ollama_base_url,
    )


simple_llm = get_llm(settings.simple_model)
complex_llm = get_llm(settings.complex_model)

#llm
def generate_response( #this will recieve queries and slected model and work further 
    query: str,
    model_name: str | None = None,
    complexity: str = "unknown",
) -> QueryResponse:
    if model_name is None:
        model_name = settings.simple_model

    llm = get_llm(model_name)

    start = time.perf_counter()
    raw_response: str = llm.invoke(query)
    elapsed_ms = (time.perf_counter() - start) * 1000 #latency timer to check the speed 


    est_prompt_tokens = max(1, len(query) // 4)
    est_completion_tokens = max(1, len(raw_response) // 4)

    return QueryResponse(
        query=query,
        response=raw_response.strip(),
        model_used=model_name,
        response_time_ms=round(elapsed_ms, 2),
        cache_hit=False,
        complexity=complexity,
        token_usage=TokenUsage(
            prompt_tokens=est_prompt_tokens,
            completion_tokens=est_completion_tokens,
            total_tokens=est_prompt_tokens + est_completion_tokens,
        ),
    )


def list_models() -> list[ModelInfo]: #list the model info
    return [
        ModelInfo(
            name=settings.simple_model,
            role="simple",
            description="Lightweight model for straightforward queries (low cost, fast)",
        ),
        ModelInfo(
            name=settings.complex_model,
            role="complex",
            description="Capable model for nuanced or multi-step queries (higher quality)",
        ),
    ]
