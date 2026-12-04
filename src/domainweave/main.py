"""DomainWeave application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from domainweave.api.routes.agent import router as agent_router
from domainweave.core.config import AppSettings, get_settings
from domainweave.core.logging import configure_logging, get_logger
from domainweave.db.session import DatabaseManager
from domainweave.domains.registry import DomainRegistry
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.runtime.service import AgentRuntimeService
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
configure_logging(level=_bootstrap_settings.log_level.value)
logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown events."""
    db_manager: DatabaseManager | None = getattr(app.state, "db_manager", None)
    if db_manager:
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

    # 1. Initialize Domain Registry
    domain_registry = DomainRegistry(config_dir=cfg.domains_config_dir)
    domain_registry.load()
    app.state.domain_registry = domain_registry

    # 2. Initialize Model Gateway
    model_gateway = ModelGateway(settings=cfg)
    app.state.model_gateway = model_gateway

    # 3. Initialize Database Manager (Milestone 5A)
    db_manager = DatabaseManager(settings=cfg)
    app.state.db_manager = db_manager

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

    audit_sink = AuditSink()
    app.state.audit_sink = audit_sink

    tool_executor = ToolExecutor(
        registry=tool_registry,
        policy_engine=policy_engine,
        audit_sink=audit_sink,
    )
    app.state.tool_executor = tool_executor

    # 6. Initialize Agent Runtime Service
    app.state.agent_service = AgentRuntimeService(
        domain_registry=domain_registry,
        model_gateway=model_gateway,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        db_manager=db_manager,
        knowledge_store=knowledge_store,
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
    )


if __name__ == "__main__":
    main()
