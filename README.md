# Distributed LLM Evaluation Platform

A reproducible evaluation service for comparing prompts, models, agents, and RAG outputs at scale. FastAPI accepts experiment definitions, Redis/RQ distributes evaluation runs, workers call pluggable LLM providers, and PostgreSQL stores every prompt, response, metric, token count, and latency measurement.

## Architecture

```mermaid
flowchart LR
  Client --> API[FastAPI API]
  API --> DB[(PostgreSQL)]
  API --> Queue[(Redis)]
  Queue --> W1[Worker]
  Queue --> W2[Worker]
  W1 --> Providers[LLM providers]
  W2 --> Providers
  W1 --> DB
  W2 --> DB
```

## Capabilities

- Versioned experiments and prompts with fully captured generation configuration
- OpenAI and OpenAI-compatible providers plus a deterministic mock provider
- Inline, JSONL, GSM8K, HumanEval, and configurable Hugging Face datasets
- Exact-match, GSM8K numeric-answer, token-F1, latency, and token-usage metrics
- Baseline comparisons with configurable quality regression thresholds
- Horizontally scalable API and workers, Docker Compose, and Kubernetes manifests
- Idempotent `(run_id, case_id)` result constraint and persisted worker failures

## Run locally

```bash
cp .env.example .env
docker compose up --build
```

The visual dashboard is available at `http://localhost:8000`. Swagger UI remains available at `http://localhost:8000/docs` for direct API exploration.

Create and run a deterministic smoke evaluation:

```bash
EXPERIMENT_ID=$(curl -s -X POST http://localhost:8000/v1/experiments \
  -H 'content-type: application/json' \
  -d '{"name":"math-prompts","description":"Compare math prompt versions"}' | jq -r .id)

curl -X POST "http://localhost:8000/v1/experiments/$EXPERIMENT_ID/runs" \
  -H 'content-type: application/json' \
  -d '{
    "provider":"mock",
    "model":"deterministic-v1",
    "prompt_template":"Solve: {question}",
    "prompt_version":"v1",
    "dataset_name":"inline",
    "dataset_config":{"cases":[{"id":"q1","question":"2 + 2","expected":"Solve 2 2"}]},
    "generation_config":{"fixed_response":"Solve 2 2"}
  }'
```

Poll `GET /v1/runs/{run_id}` for status and results. To test a new model or prompt against a completed run, pass its ID as `baseline_run_id`; the completed candidate includes a `regression` report.

## Dataset formats

Inline cases:

```json
{
  "dataset_name": "inline",
  "dataset_config": {
    "cases": [
      {"id": "1", "inputs": {"question": "Capital of France?"}, "expected": "Paris"}
    ],
    "regression_threshold": 0.02
  }
}
```

JSONL cases use the same fields, with one object per line. For GSM8K use `dataset_name: "openai/gsm8k"` and a config such as `{"subset":"main","split":"test","limit":100}`. For HumanEval use `openai/openai_humaneval`. The current HumanEval adapter captures canonical solutions and test metadata; sandboxed code execution/pass@k should be added before treating it as a production code benchmark.

## Production notes

The Kubernetes files under `k8s/base` are runnable development manifests. Production should use managed PostgreSQL and Redis, an external secret manager, Alembic migrations, TLS/ingress, authentication, rate limits, provider retry/backoff, and queue-depth-based worker autoscaling. Never apply the placeholder API-key Secret unchanged.

## Tests

```bash
python -m pip install -e '.[dev]'
pytest -q
ruff check .
```
