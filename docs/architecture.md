# DomainWeave Architecture

DomainWeave is a domain-agnostic, modular Agentic AI Platform built with Python, FastAPI, LangGraph, SQLAlchemy (async), and ChromaDB.

Domain behavior is driven by validated YAML configurations (`configs/domains/*.yaml`), while model access, tool authorization, knowledge retrieval, planning validation, and specialist agent delegation remain strictly under trusted application code control.

---

## High-Level Layered Architecture

```
API Layer            (src/domainweave/api/, src/domainweave/main.py)
   │
   ▼
Runtime Service      (src/domainweave/runtime/service.py)
   │
   ▼
Cognitive Core       (src/domainweave/agent/graph.py, nodes.py, schemas.py)
   ├── Simple Path   ──► Direct Response / Single-Step RAG / Single-Step Tool
   ├── M6 Planner    ──► TaskPlanner ─► PlanValidator ─► StepExecutor / Evaluator
   └── M7 Multi-Agent──► AgentSupervisor ─► AgentDispatcher ─► Specialist Subgraphs
   │
   ├──► Domain & Model Layer  (domains/, models/)
   ├──► Tool & Policy Layer   (tools/)
   ├──► Knowledge / RAG Layer (knowledge/)
   └──► Persistence Layer     (db/)
```

---

## Milestone 1: Application Foundation

- **Configuration (`src/domainweave/core/config.py`)**: `AppSettings` (Pydantic Settings) loads environment variables and `.env` without overriding OS env vars.
- **Logging (`src/domainweave/core/logging.py`)**: Idempotent logger configuration under the `domainweave.*` namespace.
- **Exceptions (`src/domainweave/core/exceptions.py`)**: Structured `AppError` hierarchy carrying machine-readable `error_code` values (`CONFIGURATION_ERROR`, `DOMAIN_NOT_FOUND`, `MODEL_GATEWAY_ERROR`, `TOOL_REGISTRY_ERROR`, `TOOL_EXECUTION_ERROR`, `POLICY_DENIED`, `KNOWLEDGE_ERROR`, `PLAN_VALIDATION_ERROR`, `PLAN_EXECUTION_ERROR`, `AGENT_REGISTRY_ERROR`, `AGENT_DELEGATION_ERROR`).
- **Health Endpoint (`src/domainweave/main.py`)**: `GET /health` reports app metadata and live database connectivity status.

---

## Milestone 2: Domain Registry & Model Gateway

- **Domain Registry (`src/domainweave/domains/registry.py`, `schemas.py`)**:
  - Loads and validates `configs/domains/*.yaml` at startup into frozen `DomainConfig` objects.
  - Controls per-domain `permitted_model_profiles`, `enabled_capabilities`, `knowledge_collections`, `allowed_agents`, and `DomainPolicies`.
- **Model Gateway (`src/domainweave/models/gateway.py`, `providers.py`, `schemas.py`)**:
  - Resolves named `ModelProfile` entries (`classification`, `general_response`, `embeddings`, plus OpenAI fallbacks).
  - Enforces domain-level `permitted_model_profiles` and injects provider credentials strictly from `AppSettings`.
  - Wraps asymmetric NVIDIA NIM embedding models via `_NvidiaAsymmetricEmbeddings` (`input_type="passage"` for indexing, `"query"` for search).

---

## Milestone 3: Cognitive Core & API Runtime

- **Cognitive Graph (`src/domainweave/agent/`)**:
  - `analyze_intent`: Classifies request `category`, `task_type`, `required_capabilities`, and `is_complex` using `ModelGateway`.
  - `route_request`: Deterministic router selecting between `generate_response`, `retrieve_and_generate`, `execute_tool`, `multi_step_plan`, and `unsupported_action`.
- **Runtime Service (`src/domainweave/runtime/service.py`)**: `AgentRuntimeService.execute_run()` resolves the active domain, seeds `CognitiveGraphState`, invokes the compiled LangGraph workflow, and normalizes `AgentRunResult`.
- **API Route (`src/domainweave/api/routes/agent.py`)**: Exposes `POST /api/v1/agent/run`.

---

## Milestone 4: Tool Registry, Policy Engine & Execution

- **Contracts (`src/domainweave/tools/schemas.py`)**: Immutable `ToolDefinition` models specify `input_schema`, `output_schema`, `risk_level` (`read_only`, `write`, `destructive`), `requires_approval`, `enabled`, and `required_permissions`.
- **Tool Registry (`src/domainweave/tools/registry.py`)**: Maps validated `ToolDefinition` objects to trusted Python callables; rejects duplicates and unknown tools; never exposes callables via metadata methods.
- **Policy Engine (`src/domainweave/tools/policy.py`)**: Deterministic default-deny evaluator returning `ALLOW`, `DENY`, or `REQUIRE_APPROVAL` using trusted server-side `ExecutionPrincipal` context (`ExecutionPrincipal.unauthenticated()` when auth is not configured).
- **Tool Executor (`src/domainweave/tools/executor.py`)**: Validates arguments against `input_schema` via `jsonschema`, re-evaluates policy before execution, halts approval-gated tools with `pending_approval` without running side effects, validates output against `output_schema`, and normalizes failures safely.
- **Audit Events (`src/domainweave/tools/audit.py`)**: `AuditSink` emits structured `AuditEvent` records without logging secrets, credentials, or raw prompts.
- **Demo Tools (`src/domainweave/tools/demo/`)**: Safe in-memory mock tools for payments (`lookup_payment_status`, `request_refund`) and banking (`list_recent_transactions`, `flag_suspicious_transaction`).

---

## Milestone 5A: Relational Persistence (Async MySQL / SQLite)

- **Database Manager (`src/domainweave/db/session.py`)**: Manages SQLAlchemy 2.0 `AsyncEngine` and `AsyncSession` pooling (with MySQL `asyncmy` support and `sqlite+aiosqlite:///:memory:` for offline unit tests).
- **ORM Models (`src/domainweave/db/models/`)**:
  - `AgentRunRecord` (`agent_runs`): Persists request IDs, domain IDs, status, messages, responses, routes, and tool metadata.
  - `AuditEventRecord` (`audit_events`): Persists structured audit event records.
- **Repositories (`src/domainweave/db/repositories/`)**: `RunRepository` and `AuditRepository` isolate SQL queries from runtime logic. Tables are verified/created in FastAPI `lifespan` on startup.

---

## Milestone 5B: Knowledge Engine & Domain-Scoped RAG (ChromaDB)

- **Knowledge Contracts (`src/domainweave/knowledge/schemas.py`)**: `Document`, `DocumentChunk`, `Provenance`, `SearchResult`, `RetrievedContext`, and `Citation`.
- **Header-Aware Chunking (`src/domainweave/knowledge/chunking.py`)**: `MarkdownChunker` splits along Markdown headings (`#`–`####`) while ignoring `#` inside fenced code blocks, preserves nearest `section_header`, and computes normalized SHA-256 hashes for deduplication.
- **ChromaDB Store (`src/domainweave/knowledge/store.py`)**: `ChromaKnowledgeStore` enforces strict domain-namespaced collections (`dw_{domain_id}_{collection}`), cosine similarity scoring, and explicit Model Gateway embeddings.
- **Ingestion Pipeline (`src/domainweave/knowledge/ingestion.py`)**: `KnowledgeIngestor` skips unchanged documents via hash comparison and purges stale chunks when documents change (`scripts/ingest_knowledge.py`).
- **Scoped Retriever (`src/domainweave/knowledge/retriever.py`)**: Queries only the active domain's `knowledge_collections`, filters low-similarity noise, applies keyword overlap boosting, and emits `[Doc-X]` tags and `Citation` objects.

---

## Milestone 6: Multi-Step Orchestration & Planning

- **Plan Schemas (`src/domainweave/planning/schemas.py`)**: `ExecutionPlan`, `PlanStep` (`tool_call`, `knowledge_lookup`, `reasoning`), `StepResult`, `StepEvaluation`, `ReplanDecision`, and `PlanBudget`.
- **Task Planner (`src/domainweave/planning/planner.py`)**: Decomposes complex tasks into dependency-aware steps using `ModelGateway` structured output; never invents or registers tools.
- **Deterministic Plan Validator (`src/domainweave/planning/validator.py`)**: Enforces `max_plan_steps`, `max_tool_calls_per_run`, DAG acyclicity (Kahn's algorithm), domain allowlists (`enabled_capabilities`, `knowledge_collections`), and JSON argument schemas prior to execution.
- **Step Executor (`src/domainweave/planning/executor.py`)**: Executes steps sequentially through `ToolExecutor` / `KnowledgeRetriever` / `ModelGateway` with `idempotency_key` deduplication for write tools.
- **Outcome Evaluator & Replanner (`src/domainweave/planning/evaluator.py`)**: Halts immediately on `PENDING_APPROVAL` or `DENIED`; triggers bounded replanning within `max_replan_iterations` on recoverable step failures.

---

## Milestone 7: Multi-Agent Architecture & Collaboration

### Responsibilities & Components
1. **Agent Contracts (`src/domainweave/agents/schemas.py`)**:
   - `AgentDefinition` (`agent_id`, `supported_task_types`, `permitted_domains`, `approved_model_profile`, `allowed_tool_names`, `enabled`, `AgentExecutionLimits`).
   - `AgentTask`, `AgentResult`, `AgentExecutionStatus`, and untrusted `DelegationProposal`.
2. **Agent Registry (`src/domainweave/agents/registry.py`)**:
   - Registers trusted specialist runners in Python application code (`main.py`), rejects duplicates and unknown lookups, omits internal callables from `get_definition()` / `list_definitions()`, and validates domain allowlists (`domain.allowed_agents`), task types, tool scopes, and `max_delegation_depth`.
3. **Specialist LangGraph Subgraphs (`src/domainweave/agents/specialists/`)**:
   - **Knowledge Research Agent (`knowledge_research_agent`)**: Read-only `StateGraph(KnowledgeAgentState)` backed by `KnowledgeRetriever`; returns grounded summaries and verifiable `evidence_references`.
   - **Domain Operations Agent (`domain_operations_agent`)**: `StateGraph(OperationsAgentState)` that routes all tool invocations through Milestone 4 `ToolExecutor` + `PolicyEngine` with idempotency protection; never calls tool functions directly.
   - **State Isolation & Checkpointing**: Each specialist owns an isolated `TypedDict` state, receives only minimal scoped context via `AgentTask`, and compiles with `checkpointer=None` so it inherits the parent graph's `InMemorySaver` checkpointing keyed by `thread_id` (`request_id`) in `AgentRuntimeService`.
4. **Supervisor & Dispatcher (`src/domainweave/agents/supervisor.py`, `dispatcher.py`)**:
   - **Supervisor**: Selects ready DAG steps from the validated `ExecutionPlan`, deterministically matches permitted specialists, and batches **only** independent `READ_ONLY` / `knowledge_lookup` steps for concurrent execution (`allow_parallel_agents=True`); side-effectful `WRITE` / approval-gated steps always execute sequentially.
   - **Dispatcher**: Re-validates delegation at the execution boundary, enforces `timeout_seconds`, validates `AgentResult` schemas, and emits `AuditEvent`s (`AGENT_DELEGATION`, `AGENT_RESULT`, `AGENT_VALIDATION_ERROR`) into `AuditSink`.
5. **Security & Execution Limits**:
   - Enforces `max_agent_invocations`, `max_delegation_depth`, `max_tool_calls_per_run`, and `execution_timeout_seconds`.
   - Preserves `ExecutionPrincipal.unauthenticated()`; specialists cannot modify domain configs, tool definitions, agent registrations, policies, or Model Gateway credentials.
6. **Example Multi-Agent Workflow (`banking` domain)**:
   - User asks: *"Check my recent transactions, identify unusual spending, and summarize the findings."*
   - `TaskPlanner` plans: `s1` (`list_recent_transactions`) + `s2` (`knowledge_lookup` in `banking_policies`) -> `s3` (`reasoning`).
   - `AgentSupervisor` dispatches `s1` (`domain_operations_agent`) and `s2` (`knowledge_research_agent`) in parallel, validates & aggregates outputs + `[Doc-1]` citations, runs `s3`, and synthesizes the final response.

---

## Milestone 8: Production Readiness, Security & Deployment

- **Authentication & Principal Propagation (`src/domainweave/auth/jwt.py`, `dependencies.py`)**:
  - `JWTAuthenticator` validates JWT signatures (`HS256`/`RS256`/`ES256`, JWKS or PEM public key via PyJWT), `iss`, `aud`, `exp`, `sub`, and tenant claims (`tenant_id`/`tid`/`org_id`).
  - `get_current_principal` constructs a server-side `ExecutionPrincipal` (never trusting actor identity, tenant ID, or permissions from request bodies). Unauthenticated dev fallback is blocked automatically when `ENVIRONMENT=production` or `AUTH_ENABLED=true`.
- **Authorization & Tenant Isolation (`src/domainweave/auth/authorization.py`, `knowledge/`, `db/`)**:
  - `authorize_domain_access` enforces `allowed_tenants`, `required_roles`, `required_permissions`, and `allow_unauthenticated` on `DomainConfig`.
  - `authorize_resource_access` isolates `GET /api/v1/agent/runs` and `GET /api/v1/agent/runs/{request_id}` strictly by `tenant_id` and `principal_id` (tenant admins cannot cross tenant boundaries).
  - `ChromaKnowledgeStore` & `KnowledgeRetriever` scope vector queries to `[tenant_id, "shared"]` when an authenticated/tenant context is active.
- **API Security & Resource Limits (`src/domainweave/api/middleware.py`, `security/limits.py`, `models/usage.py`, `runtime/service.py`)**:
  - `RequestSizeLimitMiddleware` enforces `api_max_request_bytes` (`413`), `TrustedHostMiddleware` validates `Host` headers, and optional `CORSMiddleware` + Uvicorn `--proxy-headers` handle reverse-proxy deployment.
  - `DatabaseRateLimiter` (`rate_limit_windows` table) enforces cross-process fixed-window limits per principal and per tenant (`429` + `Retry-After`).
  - `ConcurrencyLimiter` caps global and per-tenant active executions (`429`); `IdempotencyStore` (`idempotency_records`) replays identical `Idempotency-Key` requests and rejects mismatched payloads (`409`).
  - `AgentRuntimeService` enforces `asyncio.wait_for(..., timeout=execution_timeout_seconds)` (`504`), `graph_recursion_limit`, and `TokenUsageCallbackHandler` (reporting `"available"`, `"partial"`, or `"unavailable"` without fabricating missing provider token counts, enforcing optional `max_tokens_per_run`).
- **Durable Checkpointing & Migrations (`src/domainweave/db/checkpointer.py`, `alembic/`, `scripts/cleanup_checkpoints.py`)**:
  - Separates per-execution `request_id` from persistent conversation `thread_id`, rejecting cross-tenant `thread_id` resumption.
  - `SQLAlchemyCheckpointSaver` persists checkpoints, blobs (`MEDIUMBLOB` on MySQL), and pending writes across restarts in `lg_checkpoints`, `lg_checkpoint_blobs`, and `lg_checkpoint_writes`; `InMemorySaver` remains active in `testing`.
  - Transient DB failures use bounded exponential backoff (`run_with_retry`), production disables startup `create_all` in favor of `alembic upgrade head`, and `scripts/cleanup_checkpoints.py` prunes expired checkpoints.
- **Observability (`src/domainweave/core/logging.py`, `core/metrics.py`, `main.py`)**:
  - `CorrelationIdMiddleware` (`X-Request-ID`) and `ContextVar` logging fields bind `request_id`, `thread_id`, `tenant_id`, and `domain_id`; `CorrelationAndRedactionFilter` scrubs Bearer tokens, JWTs, API keys, and passwords; `JsonLogFormatter` emits single-line JSON when `LOG_FORMAT=json`.
  - `MetricsCollector` aggregates run, latency, reported token, tool/policy, specialist, and DB retry/error counters without storing prompts or PII, exposed via `/metrics`, `/health/live`, and `/health/ready`.
- **Containerization & Release Checklist (`Dockerfile`, `docker-compose.yml`, `deploy/nginx.conf`, `.github/workflows/ci.yml`)**:
  - Multi-stage non-root image (`domainweave` user, port `8080`), controlled `migrate` container before `app` startup, HTTPS Nginx proxy reference, and CI verification.
  - **Pre-release checklist:** set `ENVIRONMENT=production`, configure `AUTH_JWT_*` / `AUTH_JWKS_URL`, restrict `TRUSTED_HOSTS` and `FORWARDED_ALLOW_IPS`, set `DB_AUTO_CREATE_TABLES=false`, run `alembic upgrade head`, and verify `/health/ready` returns `200`.
