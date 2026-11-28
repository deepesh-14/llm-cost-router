# Cost-Aware LLM Router

A production-style GenAI engineering system that reduces LLM inference cost and response latency using **Semantic Caching** and **Intelligent Model Routing**.

## Key Concepts

1. **Semantic Caching** — Embeds incoming queries with `all-MiniLM-L6-v2` and searches a ChromaDB vector store using cosine similarity. Semantically equivalent queries return cached answers in milliseconds at zero inference cost.
2. **Intelligent Model Routing** — Classifies query complexity (word count, analytical keywords, technical signals, multi-part questions) to route simple prompts to a fast lightweight model (`qwen2.5:0.5b`) and complex prompts to a more capable model (`qwen2.5:3b`).
3. **Cost & Latency Tracking** — Logs per-request latency, token usage, model selection, cache hit rate, and estimated cost savings compared to routing every query to the complex model.

## Architecture

```
User Query
    │
    ▼
FastAPI Backend (/query)
    │
    ▼
Semantic Cache (ChromaDB + Sentence-Transformers)
    ├── Cache HIT  (similarity >= threshold) ──► Return cached response ($0.00)
    └── Cache MISS
            │
            ▼
        Complexity Router
            ├── Simple Query  ──► qwen2.5:0.5b (fast, low cost)
            └── Complex Query ──► qwen2.5:3b   (higher capability)
            │
            ▼
        Generate Response ──► Store in Cache & Record Metrics
```

## Dashboard Preview

### Metrics & Query Playground
![Cost-Aware LLM Router Dashboard Overview](assets/dashboard-overview.jpg)

### Live Query Routing & Cost Savings
![Query Routing Example](assets/query-routing-example.jpg)

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| Package Manager | `uv` |
| LLM Integration | LangChain + Ollama (`qwen2.5:0.5b`, `qwen2.5:3b`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB (cosine similarity) |
| API & Validation | FastAPI + Pydantic v2 |
| Frontend | Streamlit |
| Testing & Linting | Pytest + Ruff |

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.ai/) running locally

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/llm-cost-router.git
cd llm-cost-router

# Install dependencies
uv sync

# Pull local Ollama models
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:3b

# Configure environment
cp .env.example .env
```

### Run the Application

Start the FastAPI backend and Streamlit dashboard in two terminals:

```bash
# Terminal 1: FastAPI backend (http://localhost:8000, docs at /docs)
uv run uvicorn app.api:app --reload

# Terminal 2: Streamlit dashboard (http://localhost:8501)
uv run streamlit run app/frontend.py
```

Or run the CLI pipeline demo directly:

```bash
uv run python main.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service and model liveness check |
| `POST` | `/query` | Submit a prompt (`query`, optional `use_cache`, `force_model`) |
| `GET` | `/stats` | Aggregate tracker and semantic cache statistics |
| `GET` | `/history` | Recent request log entries (`?limit=50`) |
| `POST` | `/stats/reset` | Reset recorded metrics and history |
| `DELETE` | `/cache` | Clear all entries from ChromaDB cache |
| `GET` | `/models` | List configured simple and complex models |
| `GET` | `/config` | View current router and cache thresholds |
| `PATCH` | `/config` | Update `cache_similarity_threshold` or `complexity_word_threshold` at runtime |

## Project Structure

```
llm-cost-router/
├── app/
│   ├── __init__.py
│   ├── api.py          # FastAPI REST endpoints
│   ├── cache.py        # Semantic cache (ChromaDB + Sentence-Transformers)
│   ├── config.py       # Pydantic settings loaded from .env
│   ├── frontend.py     # Streamlit dashboard
│   ├── llm.py          # LangChain + Ollama model wrappers
│   ├── router.py       # Complexity classifier & end-to-end routing pipeline
│   ├── schemas.py      # Pydantic request/response/stats models
│   └── tracker.py      # Thread-safe cost, token, and latency tracker
├── assets/
│   ├── dashboard-overview.jpg
│   └── query-routing-example.jpg
├── tests/
│   ├── test_api.py
│   ├── test_cache.py
│   ├── test_config.py
│   ├── test_llm.py
│   ├── test_router.py
│   └── test_tracker.py
├── main.py             # CLI pipeline demo
├── pyproject.toml      # Dependencies and tool configuration
├── .env.example        # Environment variable template
└── README.md
```

## Testing

```bash
# Fast unit & API tests (no live Ollama calls)
uv run pytest tests/ -v -m "not slow"

# Full test suite including live Ollama integration tests
uv run pytest tests/ -v

# Linter
uv run ruff check .
```
