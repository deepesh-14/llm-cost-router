# 🚀 Cost-Aware LLM Router

A production-style application demonstrating three key GenAI engineering concepts:

1. **Semantic Caching** — Avoid calling an LLM when a similar question has already been answered.
2. **Intelligent Model Routing** — Select an appropriate LLM based on query complexity.
3. **Cost & Latency Optimization** — Reduce unnecessary inference calls, API costs, and response time.

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  FastAPI Backend │
└────────┬────────┘
         │
         ▼
┌─────────────────┐    Cache HIT
│ Semantic Cache   │──────────────► Return saved answer
│ (ChromaDB)       │
└────────┬────────┘
         │ Cache MISS
         ▼
┌─────────────────┐
│ Complexity       │──► Simple  → qwen2.5:0.5b (fast, cheap)
│ Router           │──► Complex → qwen2.5:3b   (capable)
└────────┬────────┘
         │
         ▼
   Generate + Cache Response
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core language |
| LangChain | LLM integration |
| FastAPI | REST API |
| Ollama | Local LLM inference |
| Sentence Transformers | Embedding generation |
| ChromaDB | Semantic vector storage |
| Pydantic | Request/config validation |
| Streamlit | Frontend dashboard |

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- [Ollama](https://ollama.ai/) running locally

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/llm-cost-router.git
cd llm-cost-router

# Install dependencies
uv sync

# Pull the required Ollama models
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:3b

# Copy and edit environment config
cp .env.example .env

# Run the sanity check
uv run python main.py
```

### Run the API Server

```bash
uv run uvicorn app.api:app --reload
```

### Run the Streamlit Dashboard

```bash
uv run streamlit run app/frontend.py
```

## Project Structure

```
llm-cost-router/
├── app/
│   ├── __init__.py        # Package init
│   ├── config.py          # Centralised settings (Pydantic)
│   ├── llm.py             # LangChain + Ollama integration
│   ├── cache.py           # Semantic cache (ChromaDB)
│   ├── router.py          # Query complexity router
│   ├── tracker.py         # Cost & latency tracker
│   ├── api.py             # FastAPI endpoints
│   └── frontend.py        # Streamlit dashboard
├── tests/
│   └── test_config.py     # Configuration tests
├── main.py                # Entry point / sanity check
├── pyproject.toml         # Dependencies & tool config
├── .env.example           # Environment template
└── README.md
```

## Development Stages

- [x] Stage 1 — Environment setup
- [x] Stage 2 — LLM integration
- [x] Stage 3 — Semantic caching
- [x] Stage 4 — Intelligent model routing
- [ ] Stage 5 — Cost & latency tracking
- [ ] Stage 6 — FastAPI integration
- [ ] Stage 7 — Frontend dashboard
- [ ] Stage 8 — Testing & deployment

## License

MIT
