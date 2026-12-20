# DomainWeave

A domain-agnostic, modular Agentic AI Platform built with Python, FastAPI, LangGraph, SQLAlchemy (async), and ChromaDB.

> **Status:** Milestones 1–8 complete (Foundation, Domain/Model Gateway, Cognitive Core, Tool Policy Engine, Async Persistence, Domain-Scoped RAG, Multi-Step Planning, Multi-Agent Supervisor & Subgraphs, and Production Hardening).

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10+ |
| [uv](https://docs.astral.sh/uv/) | 0.13+ |
| Git | any recent version |

---

## Local Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd domainweave

# 2. Install all dependencies (including dev tools)
uv sync --extra dev

# 3. Create your local environment file
cp .env.example .env
# Add your NVIDIA_NIM_API_KEY (or OPENAI_API_KEY) for live model/embedding calls
```

---

## Running the Application

```bash
# Using the console-script entry point
uv run domainweave

# Or directly with uvicorn
uv run uvicorn domainweave.main:app --port 8080
```

Interactive Swagger docs are available at `http://localhost:8080/docs` in non-production environments.

### Health & Readiness Probes

```bash
curl http://localhost:8080/health       # Legacy summary + DB check
curl http://localhost:8080/health/live  # Process liveness (200)
curl http://localhost:8080/health/ready # Readiness: loaded domains + DB ping (200 or 503)
curl http://localhost:8080/metrics      # Aggregate latency, token, tool, and DB counters
```

### Ingest Domain Knowledge (ChromaDB)

```bash
uv run python scripts/ingest_knowledge.py --domain payments --collection payment_policies
uv run python scripts/ingest_knowledge.py --domain banking --collection banking_policies
```

---

## Configuration

All settings are loaded from environment variables or a local `.env` file via `AppSettings` (`src/domainweave/core/config.py`).

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_NAME` | `DomainWeave` | Application display name |
| `ENVIRONMENT` | `development` | `development` / `testing` / `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `API_HOST` | `0.0.0.0` | Bind address |
| `API_PORT` | `8080` | Listen port |
| `MODEL_PROVIDER` | `nvidia_nim` | Primary LLM provider (`nvidia_nim` / `openai`) |
| `NVIDIA_NIM_API_KEY` | `""` | API key for NVIDIA NIM |
| `OPENAI_API_KEY` | `""` | Optional OpenAI fallback key |
| `DATABASE_URL` | `mysql+asyncmy://...` | Async SQLAlchemy URL (`mysql+asyncmy` or `sqlite+aiosqlite`) |
| `VECTOR_DB_DIR` | `data/vectorstore` | Local ChromaDB persistence directory |
| `AUTH_ENABLED` | `false` | Require Bearer JWT auth (always enforced in `production`) |
| `CHECKPOINT_BACKEND` | `auto` | `auto` (SQL in dev/prod, memory in testing), `database`, or `memory` |
| `RATE_LIMIT_ENABLED` | `true` | Cross-process DB rate limiting per tenant & principal |
| `LOG_FORMAT` | `text` | `text` or single-line structured `json` with secret redaction |

See [`.env.example`](.env.example) for the complete list of security, pool, rate-limit, concurrency, CORS, trusted-host, and proxy settings.

---

## Database Migrations & Checkpointing

```bash
# Apply Alembic migrations before starting in production
uv run alembic upgrade head

# Prune expired LangGraph checkpoints beyond CHECKPOINT_RETENTION_DAYS
uv run python scripts/cleanup_checkpoints.py
```

**MySQL Backup & Restore:**
```bash
mysqldump --single-transaction --routines --triggers -u <user> -p domainweave > backup.sql
mysql -u <user> -p domainweave < backup.sql
uv run alembic upgrade head
```

---

## Containerization & CI/CD

- **Docker Compose (MySQL + Alembic Migrate + App on port 8080):**
  ```bash
  docker compose up --build -d
  ```
- **Reverse Proxy:** Reference TLS/HTTPS termination config is in [`deploy/nginx.conf`](deploy/nginx.conf).
- **CI Pipeline:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `uv lock --check`, Ruff lint/format, SQLite Alembic migration verification, offline pytest, `pip-audit`, and non-root Docker build checks.

---

## Running Tests

```bash
# Run all offline unit tests (no live LLM or MySQL required)
uv run pytest tests/unit -v

# Run a specific suite
uv run pytest tests/unit/test_security_and_limits.py -v
```

---

## Linting and Formatting

```bash
uv run ruff check src tests scripts configs alembic
uv run ruff format --check src tests scripts alembic
```

---

## Project Layout

```
domainweave/
├── src/domainweave/
│   ├── main.py              ← FastAPI app factory, lifespan, service bootstrap
│   ├── core/                ← AppSettings, logging, exception hierarchy
│   ├── api/routes/          ← FastAPI endpoints (/api/v1/agent/run)
│   ├── agent/               ← LangGraph Cognitive Core & orchestration graph
│   ├── agents/              ← AgentRegistry, Supervisor, Dispatcher, specialist subgraphs
│   ├── planning/            ← TaskPlanner, PlanValidator, StepExecutor, OutcomeEvaluator
│   ├── tools/               ← ToolRegistry, PolicyEngine, ToolExecutor, AuditSink, demo tools
│   ├── knowledge/           ← MarkdownChunker, ChromaKnowledgeStore, KnowledgeRetriever
│   ├── db/                  ← Async DatabaseManager, ORM models, repositories
│   ├── models/              ← ModelGateway, ModelProfile, provider factory
│   ├── domains/             ← DomainRegistry & DomainConfig schemas
│   └── runtime/             ← AgentRuntimeService & checkpointed execution
├── configs/domains/         ← Domain YAML configs (general.yaml, payments.yaml, banking.yaml)
├── data/knowledge/          ← Demo domain policy Markdown documents
├── scripts/                 ← Knowledge ingestion CLI script
├── tests/unit/              ← Offline unit & graph integration test suite
└── docs/architecture.md     ← Detailed milestone-by-milestone architecture guide
```

---

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for component descriptions, execution flow, security boundaries, and milestone summaries across Milestones 1–8.
