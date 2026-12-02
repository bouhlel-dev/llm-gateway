# LLM Gateway

A self-hosted, OpenAI-compatible gateway that sits in front of Gemini, OpenAI and Ollama. One
`POST /v1/chat/completions` call gets you ordered provider failover, per-key auth and rate limits,
monthly token/cost budgets, an exact + semantic response cache, and traces/metrics/cost dashboards —
without giving your clients three different SDKs.

![Gateway overview dashboard](docs/screenshots/grafana-gateway-overview.png)

*Cache hit rate, latency by cache outcome, tokens and spend by provider and detected language, straight
from a live container.*

![Trace in Tempo](docs/screenshots/tempo-trace.png)

*One request traced end to end: auth, cache lookup, provider call, usage write.*

## What it does

| Layer | Behaviour |
| --- | --- |
| **API** | `POST /v1/chat/completions` (JSON and `stream: true` SSE), `GET /v1/models`, `GET /healthz`, `GET /metrics`. Responses are OpenAI-shaped, so any OpenAI client can point at the gateway. |
| **Routing** | Providers are tried in `GATEWAY_PROVIDER_PRIORITY` order. A provider with no API key is skipped at startup. Each hop gets bounded retries and its own circuit breaker, so a 429-ing provider is taken out of rotation instead of slowing every request. |
| **Auth** | Keys are `gwk_<id>.gws_<secret>`. Only a scrypt hash of the secret is stored, so the gateway cannot leak its own key table. |
| **Limits** | A Redis token bucket per key enforces requests/minute; Postgres usage rows enforce monthly token and cost budgets. |
| **Cache** | Exact lookup in Redis (SHA-256 of the canonical request, 1 h TTL). A miss embeds the conversation and runs a pgvector cosine search (threshold 0.91, 24 h TTL). A semantic hit is **promoted** into the exact cache, so the next identical request never touches the embedder. |
| **Cost** | Every completion is priced per million tokens and attributed to the key, provider and detected language. Cache hits are recorded at $0, which is what makes the hit-rate panel readable as money saved. |
| **Language** | `langdetect` tags each request, and that tag rides on every metric and usage row — the useful question being whether caching works equally well for Arabic and English traffic. |
| **Telemetry** | OpenTelemetry spans exported over OTLP to Tempo, Prometheus counters/histograms at `/metrics`, and a provisioned Grafana dashboard. Scrapes and health probes are excluded from tracing so the trace store stays about real traffic. |

The cache is **fail-open by design**: Redis down, embedding over deadline, pgvector unreachable — each
returns a miss and the request still gets a real answer. A cache must never become the reason a
gateway is unavailable.

The embedding call is also bounded and off the response path: the exact entry is written synchronously,
while the vector insert runs in a background task with a 10 s deadline, because the client already has
its answer by then and a stalled model download must not travel back to it.

## Requirements

- Python 3.12 (pinned `<3.13`)
- Docker Desktop, for Postgres + pgvector, Redis, Prometheus, OTel Collector, Tempo and Grafana
- Optional: `sentence-transformers` for the semantic tier. Without it the gateway still serves traffic
  on the exact cache alone.

## Quick start

```bash
cp .env.example .env          # then put a real key in GATEWAY_GEMINI_API_KEY / GATEWAY_OPENAI_API_KEY

docker compose up -d postgres redis prometheus otel-collector tempo grafana

python -m venv .venv
.venv\Scripts\activate        # source .venv/bin/activate on Linux/macOS
pip install -e ".[dev,semantic]"

gateway-key create --name demo        # prints the key once; store it now
uvicorn app.main:app --reload --port 8000
```

Then:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer <key-from-gateway-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"gateway-auto","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Send a paraphrase of the same question and the `system_fingerprint` comes back
`gateway-cache-semantic`; repeat it verbatim and it is `gateway-cache-exact`.

### Everything in containers

```bash
docker compose --profile app up -d --build
docker compose --profile app exec gateway gateway-key create --name demo
```

The gateway listens on `8010` in this mode. The Docker build installs the CPU-only torch wheel and
bakes the embedding model into the image, then sets `HF_HUB_OFFLINE=1` — so no request ever waits on
Hugging Face's CDN, and a missing model is a build failure rather than a hang.

## Services and ports

| Service | Port | Notes |
| --- | --- | --- |
| Gateway | `8010` | container mode; `8000` when run with `uvicorn` |
| Grafana | `3000` | `admin` / `gateway` by default, override with `GRAFANA_PASSWORD` |
| Prometheus | `9090` | scrapes both the host-run and container gateway |
| Tempo | `3200` | trace storage, queried through Grafana Explore |
| OTel Collector | `4318` | OTLP HTTP receiver |
| Postgres | `5433` | `pgvector/pgvector:pg16`; schema is created on startup |
| Redis | `6380` | exact cache and rate-limit buckets |

## Configuration

All settings are environment variables prefixed with `GATEWAY_` and read from `.env`; see
[`.env.example`](.env.example) for the annotated full list. The ones that change behaviour the most:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GATEWAY_PROVIDER_PRIORITY` | `gemini,openai,ollama` | Failover order. |
| `GATEWAY_SEMANTIC_CACHE_THRESHOLD` | `0.91` | Cosine similarity needed before reusing an answer. |
| `GATEWAY_SEMANTIC_CACHE_ENABLED` | `true` | `false` disables the vector tier and keeps the exact cache. |
| `GATEWAY_EMBEDDING_TIMEOUT_SECONDS` | `10` | Hard deadline for one embedding; past it the lookup is a miss. |
| `GATEWAY_CIRCUIT_FAILURE_THRESHOLD` | `3` | Failures before a provider is opened out of rotation. |
| `GATEWAY_DEFAULT_MONTHLY_COST_BUDGET_USD` | `25.00` | Per-key spend ceiling applied to newly created keys. |
| `GATEWAY_OTLP_TRACES_ENDPOINT` | unset | Leave unset to disable trace export entirely. |

## Tests

```bash
pytest -q
ruff check .
```

`tests/unit` covers routing failover and circuit behaviour, key hashing, cache states and the embedding
deadline, language tagging and metric labels. `tests/integration/test_api.py` runs the API against
fakes. Postgres-backed paths need `docker compose up -d postgres redis`.

## Layout

```
app/
  api/          routes and OpenAI-compatible schemas
  core/         settings, error types
  db/         models, repository, async engine + startup DDL (incl. the pgvector HNSW index)
  observability/  Prometheus metrics, OTel tracer setup
  providers/    base client + Gemini/OpenAI/Ollama HTTP adapters
  services/     auth, limits, routing, language, cache (exact + semantic)
  cli.py        gateway-key: key creation
deploy/         Prometheus, OTel Collector, Tempo and Grafana provisioning (dashboard included)
docs/screenshots/
tests/          unit + integration
Dockerfile      gateway image: deps + baked embedding model
docker-compose.yml
```
