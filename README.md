# LLM Cost Router

A FastAPI service that sits in front of local Ollama models and avoids unnecessary model calls. It checks a semantic cache first, and on a miss it picks a small or large model based on how complex the prompt looks. A Streamlit dashboard shows latency, cache hit rate and estimated savings.

I built this to learn how caching and routing affect LLM latency and cost, and where the simple approaches break down.

![Dashboard](assets/dashboard-overview.jpg)

## How it works

```
Query -> POST /query (FastAPI)
           |
           v
   Semantic cache (ChromaDB + all-MiniLM-L6-v2)
      |-- similarity >= threshold -> return cached answer
      |-- miss
           v
   Complexity router
      |-- simple  -> qwen2.5:0.5b
      |-- complex -> qwen2.5:3b
           v
   Generate -> store in cache -> record metrics
```

### 1. Semantic cache
Each query is embedded with `all-MiniLM-L6-v2` and compared against stored queries in ChromaDB using cosine similarity. If the best match is above the threshold (default `<value from config.py>`), the stored answer is returned without calling a model.

Exact-match caching would miss "what is a REST API" vs "explain REST APIs". Embedding similarity catches these, at the cost of occasional wrong hits when two prompts look close but need different answers.

### 2. Complexity routing
The router scores a prompt using:
- word count (threshold: `<value>` words)
- analytical keywords such as `<compare, explain why, analyze, ...>`
- technical signals such as `<code blocks, ...>`
- multi-part questions

Prompts above the score go to `qwen2.5:3b`, the rest to `qwen2.5:0.5b`. I used rules instead of a classifier model because a model call to decide which model to call would cost as much as it saves.

### 3. Tracking
Every request logs latency, tokens, model used, cache hit or miss, and estimated cost. "Savings" is computed against sending every query to the 3b model. Since Ollama runs locally, there is no real per-token bill, so the cost figure is a relative estimate using `<pricing assumption from tracker.py>`.

## Results

Tested on `<N>` prompts (`<how you made them>`) on `<your machine/CPU/GPU>`:

| Metric | Value |
|---|---|
| Cache hit rate | `<x%>` |
| Avg latency, cache hit | `<x ms>` |
| Avg latency, 0.5b | `<x s>` |
| Avg latency, 3b | `<x s>` |
| Queries routed to 0.5b | `<x%>` |
| Estimated cost reduction | `<x%>` |

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.ai/).

```bash
git clone https://github.com/deepesh-14/llm-cost-router.git
cd llm-cost-router
uv sync
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:3b
cp .env.example .env
```

```bash
# terminal 1: API (docs at http://localhost:8000/docs)
uv run uvicorn app.api:app --reload

# terminal 2: dashboard (http://localhost:8501)
uv run streamlit run app/frontend.py
```

CLI demo: `uv run python main.py`

## Configuration

Set in `.env`, and the two thresholds can also be changed at runtime with `PATCH /config`:

| Variable | Default | Meaning |
|---|---|---|
| `<CACHE_SIMILARITY_THRESHOLD>` | `<0.xx>` | Minimum cosine similarity for a cache hit |
| `<COMPLEXITY_WORD_THRESHOLD>` | `<n>` | Word count above which a prompt counts as complex |
| `<SIMPLE_MODEL>` | `qwen2.5:0.5b` | Model for simple prompts |
| `<COMPLEX_MODEL>` | `qwen2.5:3b` | Model for complex prompts |

## API

Main endpoint:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a vector database?"}'
```

Response:
```json
<paste a real response from your API here>
```

Other endpoints: `GET /health`, `/stats`, `/history`, `/models`, `/config`, `PATCH /config`, `POST /stats/reset`, `DELETE /cache`. Full list at `/docs`.

## Project structure

```
app/
  api.py        endpoints
  cache.py      semantic cache
  config.py     settings from .env
  frontend.py   Streamlit dashboard
  llm.py        Ollama model wrappers
  router.py     complexity scoring and pipeline
  schemas.py    Pydantic models
  tracker.py    metrics
tests/          pytest suite
main.py         CLI demo
```

## Tests

```bash
uv run pytest tests/ -m "not slow"   # no Ollama needed
uv run pytest tests/                 # includes live model tests
uv run ruff check .
```

## Limitations

- Routing is rule-based, so a short but hard question can go to the 0.5b model and get a weak answer.
- The cache can return a wrong answer for a similar-looking but different question. `<describe one case you actually saw>`
- Cost savings are an estimate, not a real bill.
- Cache entries never expire, so stale answers stay until `DELETE /cache`.
- `<one more thing you ran into>`

## Possible next steps

- Replace the rule-based router with a small trained classifier and compare quality.
- Add cache expiry.
- Add a quality check, for example comparing 0.5b and 3b answers on a sample set.
