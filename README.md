# ServeGate

A small AI model gateway a consulting engineer could deploy in front of a
client's model endpoints: one unified REST API, pluggable providers,
task-based routing, per-client token budgets, response caching, automatic
provider fallback, guardrails, and a queryable usage audit log — the pieces
that show up in enterprise AI solution delivery (model-serving workflows,
RAG / AI application backends, model gateways, AI observability, evaluation
and guardrail layers, container/Kubernetes deployment of an API service).

Python 3 standard library only. No external APIs, no LLM calls.

## Run

```bash
python3 main.py 8080          # serves on http://127.0.0.1:8080
python3 -m unittest discover -s tests -v
```

## API

| Method | Path | Description |
|---|---|---|
| POST | `/v1/run` | `{"client_id": "...", "task": "summarize"\|"classify", "text": "..."}` |
| GET | `/v1/clients/{id}/usage` | tokens used / budget / remaining / request count |
| GET | `/audit` | full audit log; filter with `?client_id=...` |
| GET | `/health` | status, provider list, task list |

Example:

```bash
curl -s -X POST localhost:8080/v1/run -H 'Content-Type: application/json' \
  -d '{"client_id":"acme","task":"classify","text":"The bank reported revenue and profit growth."}'
# {"client_id":"acme","task":"classify","provider":"keyword-classifier",
#  "output":"finance","tokens_charged":...,"cache_hit":false,"fallback_used":false,...}
```

## How it works

- **Providers** (`servegate/providers.py`) — a provider is any object with
  `name`, `tasks`, and `run(task, text) -> str`. Two real local providers
  ship: `extractive-summarizer` (frequency-scored extractive summarization —
  output sentences are verbatim from the input) and `keyword-classifier`
  (deterministic keyword scoring over finance / technology / health /
  sports, else `general`). Each task also has a degraded fallback provider
  (`first-sentence-summarizer`, `keyword-fallback-classifier`), and a
  `FailingProvider` exists to exercise fallback.
- **Routing** (`servegate/gateway.py`) — default routes:
  `summarize -> extractive-summarizer`, `classify -> keyword-classifier`,
  each with its fallback second. A client can override its primary provider
  per task via `register_client(..., routing={...})`.
- **Token budgets** — tokens are *estimated* as `ceil(len(text)/4)` for
  input plus output. If a client's used + estimated input tokens would
  exceed its budget, the request is rejected before any provider runs:
  HTTP **429** (`BudgetExhaustedError`). Usage is visible per client.
- **Cache** — keyed by SHA-256 of `primary provider + task + input text`.
  A cache hit returns the stored response, charges **0 tokens**, and is
  still written to the audit log with `cache_hit: true`.
- **Fallback** — if the primary provider raises, the gateway tries the
  next provider in the route. The response and audit entry record
  `fallback_used: true` and the provider that actually served.
- **Guardrails** — configured max input length and blocked terms
  (`GuardrailConfig`). Violations are rejected with HTTP 400 and a reason
  (`input length ... exceeds max length ...` / `input contains blocked
  term: ...`) and are never charged.
- **Audit / observability** — every request (success, cache hit, budget
  rejection, provider failure) appends an entry: `id, timestamp, client_id,
  task, provider, tokens, latency_ms, latency_bucket, cache_hit,
  fallback_used, status`. Query it at `GET /audit`.

## Tests

20 unittest tests, all passing (`python3 -m unittest discover -s tests -v`):
routing per task, per-client routing override, budget exhaustion blocking
the next request (unit + HTTP 429), cache hit not double-charging,
provider failure falling back and being audited, guardrails rejecting a
blocked term and oversized input (and not charging), audit entry
completeness, summarizer output being extractive, classifier (and
summarizer) determinism, and the full HTTP API (health, run, usage, audit).

## Honest limits

- The providers are **local deterministic stand-ins**, not real models:
  no LLM, no embeddings, no RAG retrieval, no external inference API.
  They exist so gateway behaviour (routing, budgets, fallback, caching,
  guardrails, audit) can be demonstrated and tested offline.
- Token counting is an **estimate** (`ceil(chars/4)`), not a real
  tokenizer for any specific model.
- All state (clients, budgets, cache, audit log) is **in-memory** and
  lost on restart. There is no database, no persistence, no multi-process
  consistency.
- There is **no auth beyond the client id** in the request body — no API
  keys, OAuth, rate limiting per IP, or TLS. Do not expose this as-is.
- This is **not a real model server**: no streaming, no batching, no GPU
  scheduling, no Kubernetes manifests, no load testing. The `http.server`
  implementation is a demo API surface, not a production serving layer.
- Guardrails are a simple length + substring blocklist, not a moderation
  model or prompt-injection defence.
