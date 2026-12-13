"""DomainWeave application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from domainweave.agents.registry import AgentRegistry
from domainweave.agents.specialists import (
    create_knowledge_agent_definition,
    create_knowledge_agent_runner,
    create_operations_agent_definition,
    create_operations_agent_runner,
)
from domainweave.api.middleware import CorrelationIdMiddleware, RequestSizeLimitMiddleware
from domainweave.api.routes.agent import router as agent_router
from domainweave.auth.jwt import JWTAuthenticator
from domainweave.core.config import AppSettings, get_settings
from domainweave.core.logging import configure_logging, get_logger
from domainweave.core.metrics import MetricsCollector
from domainweave.db.checkpointer import SQLAlchemyCheckpointSaver
from domainweave.db.session import DatabaseManager
from domainweave.domains.registry import DomainRegistry
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.runtime.service import AgentRuntimeService
from domainweave.security.limits import (
    ConcurrencyLimiter,
    DatabaseRateLimiter,
    IdempotencyStore,
)
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.demo.payment_tools import register_demo_payment_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
_bootstrap_settings = get_settings()
configure_logging(
    level=_bootstrap_settings.log_level.value,
    log_format=_bootstrap_settings.log_format,
)
logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown events."""
    cfg: AppSettings = app.state.settings
    db_manager: DatabaseManager | None = getattr(app.state, "db_manager", None)
    if db_manager and cfg.db_auto_create_tables and not cfg.is_production:
        try:
            await db_manager.create_tables()
        except Exception as exc:
            logger.warning("Could not initialize database tables at startup: %s", exc)

    yield

    if db_manager:
        await db_manager.close()


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Domain-agnostic, modular Agentic AI Platform",
        docs_url="/docs" if not cfg.is_production else None,
        redoc_url="/redoc" if not cfg.is_production else None,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.authenticator = JWTAuthenticator(cfg)
    metrics = MetricsCollector()
    app.state.metrics = metrics

    # Security & observability middleware (outermost added last)
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=cfg.api_max_request_bytes)
    if cfg.trusted_hosts and cfg.trusted_hosts != ["*"]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=cfg.trusted_hosts)
    if cfg.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
        )
    app.add_middleware(CorrelationIdMiddleware)

    # 1. Initialize Domain Registry
    domain_registry = DomainRegistry(config_dir=cfg.domains_config_dir)
    domain_registry.load()
    app.state.domain_registry = domain_registry

    # 2. Initialize Model Gateway
    model_gateway = ModelGateway(settings=cfg)
    app.state.model_gateway = model_gateway

    # 3. Initialize Database Manager (Milestone 5A) and Durable Checkpointer (Milestone 8)
    db_manager = DatabaseManager(settings=cfg, metrics=metrics)
    app.state.db_manager = db_manager

    backend = cfg.checkpoint_backend.lower().strip()
    checkpointer: BaseCheckpointSaver
    if backend == "memory" or (backend == "auto" and cfg.is_testing):
        checkpointer = InMemorySaver()
    else:
        checkpointer = SQLAlchemyCheckpointSaver(
            db_manager=db_manager,
            max_retry_attempts=cfg.db_retry_attempts,
            retry_backoff_seconds=cfg.db_retry_backoff_seconds,
        )
    app.state.checkpointer = checkpointer

    # 3b. Initialize Rate Limiter, Concurrency Limiter & Idempotency Store (Milestone 8 Stage 4)
    concurrency_limiter = ConcurrencyLimiter(
        max_global=cfg.max_concurrent_runs,
        max_per_tenant=cfg.max_concurrent_runs_per_tenant,
    )
    app.state.concurrency_limiter = concurrency_limiter

    db_guards_enabled = (not cfg.is_testing) or ("sqlite" in cfg.database_url)
    app.state.rate_limiter = (
        DatabaseRateLimiter(
            db_manager=db_manager,
            window_seconds=cfg.rate_limit_window_seconds,
            principal_limit=cfg.rate_limit_requests_per_minute,
            tenant_limit=cfg.rate_limit_tenant_requests_per_minute,
        )
        if cfg.rate_limit_enabled and db_guards_enabled
        else None
    )
    app.state.idempotency_store = (
        IdempotencyStore(
            db_manager=db_manager,
            ttl_seconds=cfg.idempotency_ttl_seconds,
        )
        if db_guards_enabled
        else None
    )

    # 4. Initialize Knowledge Store (Milestone 5B)
    knowledge_store = ChromaKnowledgeStore(persist_dir=cfg.vector_db_dir)
    app.state.knowledge_store = knowledge_store

    # 5. Initialize Tool Infrastructure (Milestone 4)
    tool_registry = ToolRegistry()
    register_demo_banking_tools(tool_registry)
    register_demo_payment_tools(tool_registry)
    app.state.tool_registry = tool_registry

    policy_engine = PolicyEngine()
    app.state.policy_engine = policy_engine

    audit_sink = AuditSink(metrics=metrics)
    app.state.audit_sink = audit_sink

    tool_executor = ToolExecutor(
        registry=tool_registry,
        policy_engine=policy_engine,
        audit_sink=audit_sink,
    )
    app.state.tool_executor = tool_executor

    # 5b. Initialize Agent Registry & Specialists (Milestone 7)
    agent_registry = AgentRegistry()
    agent_registry.register(
        create_knowledge_agent_definition(),
        create_knowledge_agent_runner(
            model_gateway=model_gateway,
            knowledge_store=knowledge_store,
        ),
    )
    agent_registry.register(
        create_operations_agent_definition(
            allowed_tool_names=tool_registry.list_tools(),
        ),
        create_operations_agent_runner(
            tool_registry=tool_registry,
            tool_executor=tool_executor,
        ),
    )
    app.state.agent_registry = agent_registry

    # 6. Initialize Agent Runtime Service
    app.state.agent_service = AgentRuntimeService(
        domain_registry=domain_registry,
        model_gateway=model_gateway,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        db_manager=db_manager,
        knowledge_store=knowledge_store,
        agent_registry=agent_registry,
        audit_sink=audit_sink,
        checkpointer=checkpointer,
        concurrency_limiter=concurrency_limiter,
        max_tokens_per_run=cfg.max_tokens_per_run,
        graph_recursion_limit=cfg.graph_recursion_limit,
        metrics=metrics,
    )

    # 7. Register routes
    _register_routes(app)

    logger.info("Application created and services initialized.")
    return app


def _register_routes(app: FastAPI) -> None:
    """Attach route handlers."""

    @app.get(
        "/health",
        summary="Health check",
        tags=["Operations"],
    )
    async def health() -> JSONResponse:
        cfg: AppSettings = app.state.settings
        db_manager: DatabaseManager | None = getattr(app.state, "db_manager", None)
        db_status = "disabled"
        if db_manager:
            db_status = "connected" if await db_manager.check_health() else "disconnected"

        return JSONResponse(
            content={
                "status": "ok",
                "app_name": cfg.app_name,
                "version": cfg.app_version,
                "environment": cfg.environment.value,
                "database": db_status,
            }
        )

    @app.get(
        "/health/live",
        summary="Liveness probe",
        tags=["Operations"],
    )
    async def liveness() -> JSONResponse:
        cfg: AppSettings = app.state.settings
        return JSONResponse(
            content={
                "status": "alive",
                "app_name": cfg.app_name,
                "version": cfg.app_version,
            }
        )

    @app.get(
        "/health/ready",
        summary="Readiness probe",
        tags=["Operations"],
    )
    async def readiness() -> JSONResponse:
        domain_registry: DomainRegistry | None = getattr(app.state, "domain_registry", None)
        db_manager: DatabaseManager | None = getattr(app.state, "db_manager", None)

        domains_ok = bool(domain_registry and domain_registry.is_loaded)
        db_ok = await db_manager.check_health() if db_manager is not None else False
        ready = domains_ok and db_ok

        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready else "not_ready",
                "checks": {
                    "domains": "ok" if domains_ok else "unavailable",
                    "database": "connected" if db_ok else "disconnected",
                },
            },
        )

    @app.get(
        "/metrics",
        summary="Aggregate operational telemetry metrics",
        tags=["Operations"],
    )
    async def get_metrics() -> JSONResponse:
        cfg: AppSettings = app.state.settings
        if not cfg.metrics_enabled:
            return JSONResponse(status_code=404, content={"detail": "Metrics disabled."})
        collector: MetricsCollector = app.state.metrics
        return JSONResponse(content=collector.snapshot())

    app.include_router(agent_router)


app = create_app()


def main() -> None:
    cfg = app.state.settings
    uvicorn.run(
        "domainweave.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=cfg.is_development,
        log_level=cfg.log_level.value.lower(),
        proxy_headers=cfg.proxy_headers_enabled,
        forwarded_allow_ips=cfg.forwarded_allow_ips,
    )


if __name__ == "__main__":
    main()
