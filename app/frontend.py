"""Streamlit frontend dashboard for the Cost-Aware LLM Router."""

from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Cost-Aware LLM Router",
    page_icon="🚀",
    layout="wide",
)


def api_get(path: str, timeout: float = 5.0) -> dict | list | None:
    """Perform a GET request against the FastAPI backend."""
    try:
        resp = httpx.get(f"{API_BASE_URL}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def api_post(path: str, payload: dict | None = None, timeout: float = 120.0) -> dict | None:
    """Perform a POST request against the FastAPI backend."""
    resp = httpx.post(f"{API_BASE_URL}{path}", json=payload or {}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_patch(path: str, payload: dict, timeout: float = 5.0) -> dict | None:
    """Perform a PATCH request against the FastAPI backend."""
    resp = httpx.patch(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_delete(path: str, timeout: float = 5.0) -> dict | None:
    """Perform a DELETE request against the FastAPI backend."""
    resp = httpx.delete(f"{API_BASE_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Sidebar — Connection status, runtime config, and controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Router Controls")
    health = api_get("/health")
    if health:
        st.success(f"Backend Connected ({API_BASE_URL})")
        st.caption(
            f"Simple: `{health['simple_model']}`  \n"
            f"Complex: `{health['complex_model']}`"
        )
    else:
        st.error(f"Backend Offline ({API_BASE_URL})")
        st.code("uv run uvicorn app.api:app --reload", language="bash")
        st.stop()

    st.divider()
    st.subheader("Query Options")
    use_cache = st.checkbox("Enable Semantic Cache", value=True)
    model_mode = st.selectbox(
        "Routing Mode",
        options=["Auto (Complexity Router)", "Force Simple", "Force Complex"],
    )
    force_model = None
    if model_mode == "Force Simple":
        force_model = health["simple_model"]
    elif model_mode == "Force Complex":
        force_model = health["complex_model"]

    st.divider()
    st.subheader("Live Thresholds")
    cfg = api_get("/config") or {}
    sim_thresh = st.slider(
        "Cache Similarity Threshold",
        min_value=0.50,
        max_value=0.99,
        value=float(cfg.get("cache_similarity_threshold", 0.85)),
        step=0.01,
    )
    word_thresh = st.slider(
        "Complexity Word Threshold",
        min_value=5,
        max_value=50,
        value=int(cfg.get("complexity_word_threshold", 20)),
        step=1,
    )
    if st.button("Apply Thresholds", use_container_width=True):
        api_patch(
            "/config",
            {
                "cache_similarity_threshold": sim_thresh,
                "complexity_word_threshold": word_thresh,
            },
        )
        st.toast("Updated router thresholds!")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Clear Cache", use_container_width=True):
            res = api_delete("/cache")
            cleared = res.get("cleared_entries", 0) if res else 0
            st.toast(f"Cleared {cleared} cached entries")
            st.rerun()
    with col_b:
        if st.button("Reset Stats", use_container_width=True):
            api_post("/stats/reset")
            st.toast("Metrics reset")
            st.rerun()


# ---------------------------------------------------------------------------
# Main Dashboard
# ---------------------------------------------------------------------------
st.title("🚀 Cost-Aware LLM Router")
st.caption(
    "Semantic Caching (ChromaDB) • Intelligent Model Routing (Ollama) • "
    "Cost & Latency Optimization"
)

stats_data = api_get("/stats") or {}
tracker_stats = stats_data.get("tracker", {})
cache_stats = stats_data.get("cache", {})

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Requests", tracker_stats.get("total_requests", 0))
m2.metric(
    "Cache Hit Rate",
    f"{tracker_stats.get('cache_hit_rate', 0.0) * 100:.1f}%",
    f"{cache_stats.get('total_entries', 0)} cached",
)
m3.metric(
    "Cost Saved",
    f"{tracker_stats.get('savings_pct', 0.0):.1f}%",
    f"${tracker_stats.get('total_saved_usd', 0.0):.6f} saved",
)
m4.metric(
    "Avg Cache Latency",
    f"{tracker_stats.get('avg_cache_hit_latency_ms', 0.0):.1f} ms",
)
m5.metric(
    "Avg LLM Latency",
    f"{tracker_stats.get('avg_llm_latency_ms', 0.0):.1f} ms",
)

st.divider()

# ---------------------------------------------------------------------------
# Query Playground
# ---------------------------------------------------------------------------
st.subheader("💬 Query Playground")

sample_cols = st.columns(3)
samples = [
    ("Simple Factual", "What is the capital of France?"),
    (
        "Complex Comparison",
        "Compare SQL and NoSQL databases and explain their trade-offs.",
    ),
    (
        "Paraphrase (Test Cache)",
        "Compare SQL vs NoSQL databases and explain their trade-offs",
    ),
]
for idx, (label, sample_q) in enumerate(samples):
    if sample_cols[idx].button(label, use_container_width=True):
        st.session_state["query_input"] = sample_q

query_text = st.text_area(
    "Enter your prompt:",
    key="query_input",
    height=90,
    placeholder="Ask a simple question or a complex analytical prompt...",
)

if st.button("Send Query", type="primary"):
    if not query_text.strip():
        st.warning("Please enter a query first.")
    else:
        with st.spinner("Routing query..."):
            try:
                result = api_post(
                    "/query",
                    {
                        "query": query_text.strip(),
                        "use_cache": use_cache,
                        "force_model": force_model,
                    },
                )
                st.session_state["last_result"] = result
            except Exception as exc:
                st.error(f"Request failed: {exc}")

if "last_result" in st.session_state and st.session_state["last_result"]:
    res = st.session_state["last_result"]
    if res.get("cache_hit"):
        st.success(
            f"⚡ **SEMANTIC CACHE HIT** — Similarity: `{res.get('similarity_score')}` "
            f"| Matched: *\"{res.get('matched_query')}\"*"
        )
    else:
        st.info(
            f"🧭 **ROUTED TO {res.get('complexity', 'unknown').upper()} MODEL** "
            f"(`{res.get('model_used')}`)"
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", res.get("model_used", "unknown"))
    c2.metric("Latency", f"{res.get('response_time_ms', 0.0):,.2f} ms")
    c3.metric("Est. Cost", f"${res.get('estimated_cost_usd', 0.0):.6f}")
    c4.metric("Saved vs 3B", f"${res.get('cost_saved_usd', 0.0):.6f}")

    if res.get("routing_reason"):
        st.caption(f"**Routing Decision:** {res['routing_reason']}")

    st.markdown("**Response:**")
    st.write(res.get("response", ""))

st.divider()

# ---------------------------------------------------------------------------
# Analytics & Request History
# ---------------------------------------------------------------------------
col_chart, col_hist = st.columns([1, 2])

with col_chart:
    st.subheader("📊 Routing Breakdown")
    breakdown = pd.DataFrame(
        {
            "Count": [
                tracker_stats.get("cache_hits", 0),
                tracker_stats.get("simple_routed", 0),
                tracker_stats.get("complex_routed", 0),
            ]
        },
        index=["Cache Hit", "Simple Model", "Complex Model"],
    )
    st.bar_chart(breakdown)

with col_hist:
    st.subheader("📜 Recent Request History")
    history = api_get("/history?limit=20") or []
    if history:
        df = pd.DataFrame(history)[
            [
                "query",
                "model_used",
                "complexity",
                "cache_hit",
                "response_time_ms",
                "estimated_cost_usd",
                "cost_saved_usd",
            ]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No requests recorded yet. Submit a query above to see live metrics!")
