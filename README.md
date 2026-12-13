# DomainWeave

A domain-agnostic, modular Agentic AI Platform built with Python, FastAPI, LangGraph, SQLAlchemy (async), and ChromaDB.

> **Status:** Milestones 1–7 complete (Foundation, Domain/Model Gateway, Cognitive Core, Tool Policy Engine, Async Persistence, Domain-Scoped RAG, Multi-Step Planning, and Multi-Agent Supervisor & Specialist Subgraphs).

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
uv run uvicorn domainweave.main:app --port 8000
```

Interactive Swagger docs are available at `http://localhost:8000/docs` in non-production environments.

### Health check

```bash
curl http://localhost:8000/health
# {"status":"ok","app_name":"DomainWeave","version":"0.1.0","environment":"development","database":"connected"}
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
| `API_PORT` | `8000` | Listen port |
| `MODEL_PROVIDER` | `nvidia_nim` | Primary LLM provider (`nvidia_nim` / `openai`) |
| `NVIDIA_NIM_API_KEY` | `""` | API key for NVIDIA NIM |
| `OPENAI_API_KEY` | `""` | Optional OpenAI fallback key |
| `DATABASE_URL` | `mysql+asyncmy://...` | Async SQLAlchemy URL (`mysql+asyncmy` or `sqlite+aiosqlite`) |
| `VECTOR_DB_DIR` | `data/vectorstore` | Local ChromaDB persistence directory |

---

## Running Tests

```bash
# Run all offline unit tests (158 tests — no live LLM or DB required)
uv run pytest tests/unit -v

# Run a specific suite
uv run pytest tests/unit/test_multi_agent_graph.py -v
```

---

## Linting and Formatting

```bash
uv run ruff check src tests scripts configs
uv run ruff format --check src tests scripts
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

See [`docs/architecture.md`](docs/architecture.md) for component descriptions, execution flow, security boundaries, and milestone summaries across Milestones 1–7.
