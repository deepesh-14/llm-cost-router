#it connects the Semantic cache, complexity classifier(like which model to choose) LLM integration and cost tracker
from __future__ import annotations

import re #expression module
import time # time related functionality

from app.cache import SemanticCache, get_cache #for checking the cache things 
from app.config import settings
from app.llm import generate_response #to call for the ollama, as ollama directly cant talk 
from app.schemas import QueryResponse, RoutingDecision, TokenUsage
from app.tracker import CostTracker, get_tracker

_TECHNICAL_SIGNALS = ( # characteristics for each requests 
    "```",
    "step by step",
    "step-by-step",
    "architecture",
    "algorithm",
    "implement",
    "design a",
    "in detail",
)

# core classify complexity
# This function receives the user's query and returns a RoutingDecision object.
def classify_complexity(query: str) -> RoutingDecision:
    normalized = " ".join(query.strip().split())#Obviously for normalization what else it can be for Removes leading and trailing whitespace also Converts a separate copy of the query to lowercase.
    lowered = normalized.lower()
    words = normalized.split()
    word_count = len(words)# we set it to 20 or 30 to threshold for like complexity thing

    matched_keywords = [
        kw
        for kw in settings.complexity_keyword_list #reads the keyword list
        if kw and re.search(rf"\b{re.escape(kw)}\b", lowered)
    ]
    matched_signals = [sig for sig in _TECHNICAL_SIGNALS if sig in lowered]
    question_marks = normalized.count("?") # multiple questions to be handled by complex model

    reasons: list[str] = []
    if word_count >= settings.complexity_word_threshold: #calculates the number of resulting elements.
        reasons.append(
            f"word count ({word_count}) >= threshold ({settings.complexity_word_threshold})"
        )
    if matched_keywords:
        reasons.append(f"matched complexity keywords: {', '.join(matched_keywords)}")
    if matched_signals:
        reasons.append(f"matched technical signals: {', '.join(matched_signals)}")
    if question_marks > 1:
        reasons.append(f"multi-part query ({question_marks} questions)")

    if reasons:
        return RoutingDecision(
            complexity="complex",
            selected_model=settings.complex_model,
            word_count=word_count,
            matched_keywords=matched_keywords,
            reasons=reasons,
        )

    return RoutingDecision(
        complexity="simple",
        selected_model=settings.simple_model,
        word_count=word_count,
        matched_keywords=[],
        reasons=[
            f"short, straightforward query ({word_count} words, no complexity triggers)"
        ],
    )


def route_and_answer( #to check which model to be selected. also checking the semantic cache if already the thing is stored in the cache or not
    query: str,
    cache: SemanticCache | None = None,
    tracker: CostTracker | None = None,
    use_cache: bool = True,#to use semantic cache or not 
    track: bool = True,
    force_model: str | None = None,
) -> QueryResponse:
    active_cache = cache if cache is not None else (get_cache() if use_cache else None)
    active_tracker = tracker if tracker is not None else (get_tracker() if track else None)

    if use_cache and active_cache is not None:
        cache_start = time.perf_counter()
        hit = active_cache.lookup(query)
        if hit is not None:
            elapsed_ms = (time.perf_counter() - cache_start) * 1000
            est_prompt = max(1, len(query) // 4)
            est_completion = max(1, len(hit.response) // 4)
            cached_result = QueryResponse(
                query=query,
                response=hit.response,
                model_used=hit.model_used,
                response_time_ms=round(elapsed_ms, 2),
                cache_hit=True,
                similarity_score=hit.similarity,
                matched_query=hit.matched_query,
                complexity=hit.complexity,
                routing_reason=(
                    f"Semantic cache hit (similarity={hit.similarity:.4f}, "
                    f"originally answered by {hit.model_used})"
                ),
                token_usage=TokenUsage(
                    prompt_tokens=est_prompt,
                    completion_tokens=est_completion,
                    total_tokens=est_prompt + est_completion,
                ),
            )
            if track and active_tracker is not None:
                active_tracker.record(cached_result)
            return cached_result

    decision = classify_complexity(query)
    target_model = force_model or decision.selected_model
    routing_reason = (
        f"Manual model override: {force_model}"
        if force_model
        else f"Routed to {decision.complexity} model ({'; '.join(decision.reasons)})"
    )

    result = generate_response(
        query=query,
        model_name=target_model,
        complexity=decision.complexity,
    )
    result.routing_reason = routing_reason

    if use_cache and active_cache is not None:
        active_cache.store(
            query=query,
            response=result.response,
            model_used=result.model_used,
            complexity=result.complexity,
        )

    if track and active_tracker is not None:
        active_tracker.record(result)

    return result
    #architecture will be  
# user query
#Initalize cache and tracker 
#is caching enabled if yes then cache lookup
#hit or miss thing
#return and choose complexity
#force which model to use and generate an answer
#store response
#return response
