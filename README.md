# LLM Cost Router

A FastAPI service that sits in front of local Ollama models and avoids unnecessary model calls. It checks a semantic cache first and, on a cache miss, selects a small or large model based on rule-based query complexity detection. A Streamlit dashboard displays latency, cache hit rate, model usage, and estimated cost savings.

I built this project to understand how semantic caching and model routing affect LLM latency and inference costs, and to explore where these simple optimization techniques break down.

![Dashboard](assets/dashboard-overview.jpg)

## How it works

```text
User Query
    |
    v
POST /query (FastAPI)
    |
    v
Semantic Cache
(ChromaDB + all-MiniLM-L6-v2)
    |
    |-- Similarity >= threshold --> Return cached answer
    |
    |-- Cache miss
            |
            v
      Complexity Router
            |
            |-- Simple  --> qwen2.5:0.5b
            |
            |-- Complex --> qwen2.5:3b
            |
            v
      Generate response using Ollama
            |
            v
      Store query and response in cache
            |
            v
      Record request metrics and estimated cost
            |
            v
      Return response
```

## 1. Semantic caching

Each incoming query is converted into an embedding using `all-MiniLM-L6-v2`. ChromaDB stores the query embeddings along with their corresponding answers and metadata.

When a new query arrives:

1. Generate its embedding.
2. Search ChromaDB for the closest stored query using cosine distance.
3. Convert the returned cosine distance into a similarity score.
4. Compare the score against the configured threshold.
5. If the score meets the threshold, return the stored answer without invoking Ollama.
6. Otherwise, continue to the complexity router.

The default similarity threshold is `0.85`.

For example:

- Original query: `What is machine learning?`
- New query: `Explain what machine learning is`

These queries have different wording but similar meaning. The semantic cache can identify them as related and potentially reuse the previous answer.

The trade-off is that semantically similar queries are not always interchangeable. A high similarity score does not guarantee that two queries have the same intent.

## 2. Complexity-aware model routing

The router uses rule-based heuristics rather than calling another language model to classify query complexity.

It checks four types of signals:

- **Word count:** A query containing 20 or more words is classified as complex.
- **Analytical keywords:** Keywords and phrases such as `explain`, `compare`, `analyze`, `evaluate`, `discuss`, `why`, and `how does`.
- **Technical signals:** Phrases or content such as `step by step`, `architecture`, `algorithm`, `implement`, `design a`, `in detail`, and code blocks.
- **Multiple questions:** More than one question mark indicates a multi-part query.

If any of these conditions are triggered, the query is classified as complex.

| Query complexity | Selected model |
|---|---|
| Simple | `qwen2.5:0.5b` |
| Complex | `qwen2.5:3b` |

I used rule-based routing because invoking an additional LLM just to decide which LLM should answer would introduce extra latency and model overhead.

The approach is intentionally lightweight, but it has limitations. A short question requiring difficult reasoning may be classified as simple, while a long but straightforward question may be classified as complex.

## 3. Cost and performance tracking

The `CostTracker` records request-level metrics, including:

- Query and selected model
- Response latency
- Cache hit or miss
- Query complexity
- Estimated token usage
- Estimated inference cost
- Estimated savings compared with always using the complex model

Since Ollama runs locally, there is no actual per-token API bill. Therefore, the project uses configurable reference prices to estimate relative savings.

The default pricing assumptions are:

| Model category | Input cost per 1M tokens | Output cost per 1M tokens |
|---|---:|---:|
| Simple model | $0.15 | $0.60 |
| Complex model | $2.50 | $10.00 |

The tracker calculates a hypothetical baseline cost assuming every request uses the complex model. It compares that baseline with the estimated cost of the selected model.

For cache hits, the estimated inference cost is zero because no Ollama model is invoked.

**Important:** Token counts are approximated using character length divided by four, rather than an actual model tokenizer. The resulting cost and savings figures are illustrative estimates, not actual billing data.

## Results and benchmarking

A reproducible benchmark with recorded hardware specifications and latency measurements has not yet been documented in this README. I have therefore not included unverified performance figures.

For a meaningful comparison, test the same query set under these conditions:

1. Cache disabled, using the small model.
2. Cache disabled, using the complex model.
3. Cache enabled, with both first-time queries and semantically similar repeated queries.

Record the machine specifications, number of prompts, model warm-up conditions, and average latency for each scenario.

Metrics to report:

| Metric | Result |
|---|---|
| Number of benchmark prompts | Not measured |
| Cache hit rate | Not measured |
| Average cache-hit latency | Not measured |
| Average small-model latency | Not measured |
| Average complex-model latency | Not measured |
| Percentage routed to the small model | Not measured |
| Estimated cost reduction | Not measured |

## Setup

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)

### Installation

```bash
git clone https://github.com/deepesh-14/llm-cost-router.git
cd llm-cost-router

uv sync

ollama pull qwen2.5:0.5b
ollama pull qwen2.5:3b

cp .env.example .env
```

### Run the application

Start the FastAPI server:

```bash
uv run uvicorn app.api:app --reload
```

API documentation:

`http://localhost:8000/docs`

Start the Streamlit dashboard in another terminal:

```bash
uv run streamlit run app/frontend.py
```

Dashboard:

`http://localhost:8501`

Run the CLI demonstration:

```bash
uv run python main.py
```

## Configuration

Settings are defined in `app/config.py` and can be overridden through environment variables in `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `CACHE_SIMILARITY_THRESHOLD` | `0.85` | Minimum cosine similarity required for a cache hit |
| `COMPLEXITY_WORD_THRESHOLD` | `20` | Word count that triggers complex classification |
| `SIMPLE_MODEL` | `qwen2.5:0.5b` | Model selected for simple queries |
| `COMPLEX_MODEL` | `qwen2.5:3b` | Model selected for complex queries |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Model used to generate query embeddings |
| `CHROMA_PERSIST_DIR` | `./chroma_data` | Directory used for persistent ChromaDB storage |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |

The complexity keywords are configurable through `COMPLEXITY_KEYWORDS`. The default list is:

`explain, compare, analyze, evaluate, discuss, why, how does, what are the differences, pros and cons, trade-offs`

The cache similarity threshold and complexity word threshold can also be updated at runtime using `PATCH /config`.

## API

### Main endpoint

`POST /query`

Example:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a vector database?"}'
```

The response includes the generated answer, model used, cache status, similarity score when applicable, routing reason, response latency, estimated token usage, and estimated cost.

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check API health |
| `GET /stats` | Retrieve cache and tracking statistics |
| `GET /history` | Retrieve request history |
| `GET /models` | List configured models |
| `GET /config` | Retrieve current configuration |
| `PATCH /config` | Update supported runtime settings |
| `POST /stats/reset` | Reset tracking statistics |
| `DELETE /cache` | Clear stored semantic cache entries |

The complete API specification is available at `/docs`.

## Project structure

```text
llm-cost-router/
│
├── app/
│   ├── __init__.py
│   ├── api.py          # FastAPI endpoints
│   ├── cache.py        # Semantic cache using ChromaDB
│   ├── config.py       # Application settings
│   ├── frontend.py     # Streamlit dashboard
│   ├── llm.py          # Ollama model integration
│   ├── router.py       # Complexity classification and routing pipeline
│   ├── schemas.py      # Pydantic request and response models
│   └── tracker.py      # Latency, token and cost tracking
│
├── tests/              # Pytest test suite
├── assets/             # Dashboard screenshots
├── main.py             # CLI demonstration
├── pyproject.toml      # Project dependencies and configuration
└── README.md
```

## Tests

Run the test suite without live Ollama model calls:

```bash
uv run pytest tests/ -m "not slow"
```

Run all tests, including live model tests:

```bash
uv run pytest tests/
```

Run linting:

```bash
uv run ruff check .
```

The test suite covers complexity classification, semantic cache behavior, cache hits and misses, and routing behavior.

## Limitations

- **Rule-based routing:** The router relies on word count and keyword signals. It does not understand the actual reasoning difficulty of a query.
- **Potential false cache hits:** Similar-looking queries can have different meanings or require different answers. For example, a question about Java and a question about JavaScript could be incorrectly treated as similar. This is an illustrative risk, not a documented false hit from my testing.
- **Estimated costs:** Ollama runs locally, so the cost figures are hypothetical comparisons based on configurable reference prices.
- **Approximate token counts:** Token usage is estimated using character length divided by four, not an actual tokenizer.
- **No cache expiration:** Cache entries do not automatically expire. They remain stored until manually cleared.
- **In-memory metrics:** Request history and tracking statistics are stored in memory and are lost when the application process restarts.
- **Machine-dependent latency:** Model response times depend on hardware, available memory, model loading, and whether the model is already warm.

## Possible next steps

- Replace the rule-based router with a lightweight trained classifier and compare routing accuracy.
- Add cache expiration using TTL.
- Introduce a quality evaluation mechanism to detect incorrect semantic cache hits.
- Benchmark model latency and answer quality across different query categories.
- Persist tracking history so metrics survive application restarts.
- Compare estimated savings with measured hardware resource consumption.
