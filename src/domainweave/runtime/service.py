"""Agent Runtime Service — coordinates request lifecycle, graph execution, and persistence."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import nullcontext
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from domainweave.agent.graph import build_cognitive_graph
from domainweave.agent.schemas import (
    AgentRunMetadata,
    AgentRunRequest,
    AgentRunResult,
    CognitiveGraphState,
    RunStatus,
)
from domainweave.agents.registry import AgentRegistry
from domainweave.auth.authorization import authorize_domain_access
from domainweave.core.exceptions import AuthorizationError, ExecutionTimeoutError
from domainweave.core.logging import reset_correlation_context, set_correlation_context
from domainweave.core.metrics import MetricsCollector
from domainweave.db.repositories.run_repo import RunRepository
from domainweave.db.session import DatabaseManager, run_with_retry
from domainweave.domains.registry import DomainRegistry
from domainweave.domains.schemas import DomainConfig
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.schemas import Citation
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.models.usage import TokenUsageCallbackHandler
from domainweave.security.limits import ConcurrencyLimiter
from domainweave.tools.audit import AuditSink
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import ExecutionPrincipal, PolicyEngine
from domainweave.tools.registry import ToolRegistry

logger = logging.getLogger("domainweave.runtime.service")


class AgentRuntimeService:
    """Coordinates domain validation, graph invocation, and result normalization."""

    def __init__(
        self,
        domain_registry: DomainRegistry,
        model_gateway: ModelGateway,
        tool_registry: ToolRegistry | None = None,
        tool_executor: ToolExecutor | None = None,
        db_manager: DatabaseManager | None = None,
        knowledge_store: ChromaKnowledgeStore | None = None,
        retriever: KnowledgeRetriever | None = None,
        agent_registry: AgentRegistry | None = None,
        audit_sink: AuditSink | None = None,
        enable_checkpointing: bool = True,
        checkpointer: BaseCheckpointSaver | None = None,
        concurrency_limiter: ConcurrencyLimiter | None = None,
        max_tokens_per_run: int | None = None,
        graph_recursion_limit: int = 60,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.checkpointer = (
            checkpointer
            if checkpointer is not None
            else (InMemorySaver() if enable_checkpointing else None)
        )
        self.domain_registry = domain_registry
        self.model_gateway = model_gateway
        self.tool_registry = tool_registry or ToolRegistry()
        self.metrics = metrics
        self.audit_sink = audit_sink or AuditSink(metrics=metrics)
        self.tool_executor = tool_executor or ToolExecutor(
            registry=self.tool_registry,
            policy_engine=PolicyEngine(),
            audit_sink=self.audit_sink,
        )
        self.db_manager = db_manager
        self.knowledge_store = knowledge_store
        self.agent_registry = agent_registry or AgentRegistry()
        self.concurrency_limiter = concurrency_limiter
        self.max_tokens_per_run = max_tokens_per_run
        self.graph_recursion_limit = graph_recursion_limit

        self.graph = build_cognitive_graph(
            model_gateway=self.model_gateway,
            tool_registry=self.tool_registry,
            tool_executor=self.tool_executor,
            knowledge_store=self.knowledge_store,
            retriever=retriever,
            agent_registry=self.agent_registry,
            audit_sink=self.audit_sink,
            checkpointer=self.checkpointer,
        )

    async def execute_run(
        self,
        request: AgentRunRequest,
        *,
        principal: ExecutionPrincipal | None = None,
    ) -> AgentRunResult:
        """Executes a single cognitive run and persists results."""
        active_principal = principal or ExecutionPrincipal.unauthenticated()

        # 1. Resolve and validate domain
        domain = self.domain_registry.get_domain(request.domain_id)
        if isinstance(domain, DomainConfig):
            authorize_domain_access(active_principal, domain)

        raw_collections = getattr(domain, "knowledge_collections", [])
        knowledge_collections = (
            list(raw_collections) if isinstance(raw_collections, (list, tuple)) else []
        )
        raw_agents = getattr(domain, "allowed_agents", [])
        allowed_agents = list(raw_agents) if isinstance(raw_agents, (list, tuple)) else []
        policies = getattr(domain, "policies", None)

        raw_req_citations = getattr(policies, "require_citations", False)
        require_citations = raw_req_citations if isinstance(raw_req_citations, bool) else False

        raw_multi_step = getattr(policies, "allow_multi_step", False)
        allow_multi_step = raw_multi_step if isinstance(raw_multi_step, bool) else False

        raw_max_steps = getattr(policies, "max_plan_steps", 6)
        max_plan_steps = raw_max_steps if isinstance(raw_max_steps, int) else 6

        raw_max_tools = getattr(policies, "max_tool_calls_per_run", 5)
        max_tool_calls = raw_max_tools if isinstance(raw_max_tools, int) else 5

        raw_max_replan = getattr(policies, "max_replan_iterations", 2)
        max_replan = raw_max_replan if isinstance(raw_max_replan, int) else 2

        raw_timeout = getattr(policies, "execution_timeout_seconds", 120.0)
        timeout_seconds = float(raw_timeout) if isinstance(raw_timeout, (int, float)) else 120.0

        raw_max_agents = getattr(policies, "max_agent_invocations", 6)
        max_agent_invocations = raw_max_agents if isinstance(raw_max_agents, int) else 6

        raw_max_depth = getattr(policies, "max_delegation_depth", 1)
        max_delegation_depth = raw_max_depth if isinstance(raw_max_depth, int) else 1

        raw_parallel = getattr(policies, "allow_parallel_agents", True)
        allow_parallel_agents = raw_parallel if isinstance(raw_parallel, bool) else True

        # 2. Separate request_id (unique per run) from thread_id (conversation/workflow thread)
        run_started = time.monotonic()
        request_id = str(uuid4())
        thread_id = (request.thread_id or request_id).strip()
        corr_token = set_correlation_context(
            request_id=request_id,
            thread_id=thread_id,
            tenant_id=active_principal.tenant_id,
            domain_id=domain.domain_id,
        )

        try:
            return await self._execute_with_correlation(
                request=request,
                domain=domain,
                active_principal=active_principal,
                request_id=request_id,
                thread_id=thread_id,
                run_started=run_started,
                knowledge_collections=knowledge_collections,
                allowed_agents=allowed_agents,
                require_citations=require_citations,
                allow_multi_step=allow_multi_step,
                max_plan_steps=max_plan_steps,
                max_tool_calls=max_tool_calls,
                max_replan=max_replan,
                timeout_seconds=timeout_seconds,
                max_agent_invocations=max_agent_invocations,
                max_delegation_depth=max_delegation_depth,
                allow_parallel_agents=allow_parallel_agents,
            )
        finally:
            reset_correlation_context(corr_token)

    async def _execute_with_correlation(
        self,
        *,
        request: AgentRunRequest,
        domain: object,
        active_principal: ExecutionPrincipal,
        request_id: str,
        thread_id: str,
        run_started: float,
        knowledge_collections: list[str],
        allowed_agents: list[str],
        require_citations: bool,
        allow_multi_step: bool,
        max_plan_steps: int,
        max_tool_calls: int,
        max_replan: int,
        timeout_seconds: float,
        max_agent_invocations: int,
        max_delegation_depth: int,
        allow_parallel_agents: bool,
    ) -> AgentRunResult:
        if request.thread_id and self.db_manager is not None:
            async for session in self.db_manager.get_session():
                repo = RunRepository(session)
                existing = await repo.get_latest_by_thread_id(thread_id)
                if existing is not None and existing.tenant_id != active_principal.tenant_id:
                    raise AuthorizationError("Cross-tenant thread resumption is denied.")

        initial_state: CognitiveGraphState = {
            "domain_id": domain.domain_id,  # type: ignore[attr-defined]
            "message": request.message,
            "principal": active_principal.to_dict(),
            "permitted_profiles": list(domain.permitted_model_profiles),  # type: ignore[attr-defined]
            "enabled_capabilities": list(domain.enabled_capabilities),  # type: ignore[attr-defined]
            "knowledge_collections": knowledge_collections,
            "allowed_agents": allowed_agents,
            "require_citations": require_citations,
            "allow_multi_step": allow_multi_step,
            "max_plan_steps": max_plan_steps,
            "max_tool_calls_per_run": max_tool_calls,
            "max_replan_iterations": max_replan,
            "execution_timeout_seconds": timeout_seconds,
            "max_agent_invocations": max_agent_invocations,
            "max_delegation_depth": max_delegation_depth,
            "allow_parallel_agents": allow_parallel_agents,
            "request_id": request_id,
        }

        # 3. Execute LangGraph workflow with concurrency guard, timeout, tracing metadata & metrics
        usage_handler = TokenUsageCallbackHandler(
            max_tokens_per_run=self.max_tokens_per_run,
            metrics=self.metrics,
        )
        invoke_config: dict = {
            "recursion_limit": self.graph_recursion_limit,
            "callbacks": [usage_handler],
            "tags": [
                f"domain:{domain.domain_id}",  # type: ignore[attr-defined]
                f"tenant:{active_principal.tenant_id}",
            ],
            "metadata": {
                "request_id": request_id,
                "thread_id": thread_id,
                "tenant_id": active_principal.tenant_id,
                "domain_id": domain.domain_id,  # type: ignore[attr-defined]
            },
        }
        if self.checkpointer is not None:
            invoke_config["configurable"] = {
                "thread_id": thread_id,
                "tenant_id": active_principal.tenant_id,
            }

        limiter_ctx = (
            self.concurrency_limiter.acquire(active_principal.tenant_id)
            if self.concurrency_limiter is not None
            else nullcontext()
        )
        try:
            async with limiter_ctx:
                final_state = await asyncio.wait_for(
                    self.graph.ainvoke(initial_state, config=invoke_config),
                    timeout=timeout_seconds,
                )
        except asyncio.TimeoutError as exc:
            duration_ms = round((time.monotonic() - run_started) * 1000.0, 2)
            if self.metrics is not None:
                self.metrics.record_graph_run(
                    domain_id=domain.domain_id,  # type: ignore[attr-defined]
                    status="timeout",
                    duration_ms=duration_ms,
                )
            logger.warning(
                "Execution timed out after %.1fs (request_id=%s, domain=%s, duration_ms=%.2f).",
                timeout_seconds,
                request_id,
                domain.domain_id,  # type: ignore[attr-defined]
                duration_ms,
            )
            raise ExecutionTimeoutError(
                f"Agent execution timed out after {timeout_seconds:.1f}s."
            ) from exc
        except asyncio.CancelledError:
            duration_ms = round((time.monotonic() - run_started) * 1000.0, 2)
            if self.metrics is not None:
                self.metrics.record_graph_run(
                    domain_id=domain.domain_id,  # type: ignore[attr-defined]
                    status="cancelled",
                    duration_ms=duration_ms,
                )
            logger.info(
                "Execution cancelled (request_id=%s, domain=%s, duration_ms=%.2f).",
                request_id,
                domain.domain_id,  # type: ignore[attr-defined]
                duration_ms,
            )
            raise
        except Exception:
            duration_ms = round((time.monotonic() - run_started) * 1000.0, 2)
            if self.metrics is not None:
                self.metrics.record_graph_run(
                    domain_id=domain.domain_id,  # type: ignore[attr-defined]
                    status="error",
                    duration_ms=duration_ms,
                )
            raise

        usage_summary = usage_handler.summary()
        duration_ms = round((time.monotonic() - run_started) * 1000.0, 2)

        # 4. Normalize result
        status_str = final_state.get("status", RunStatus.FAILED.value)
        try:
            status = RunStatus(status_str)
        except ValueError:
            status = RunStatus.FAILED

        if self.metrics is not None:
            self.metrics.record_graph_run(
                domain_id=domain.domain_id,  # type: ignore[attr-defined]
                status=status.value,
                duration_ms=duration_ms,
            )

        logger.info(
            "Run finished status=%s route=%s duration_ms=%.2f tokens=%s llm_calls=%d",
            status.value,
            final_state.get("route", "unknown"),
            duration_ms,
            usage_summary.total_tokens if usage_summary.total_tokens is not None else "unavailable",
            usage_summary.llm_calls,
        )

        analysis = final_state.get("analysis", {})
        intent_cat = analysis.get("category", "unknown")

        raw_citations = final_state.get("citations", [])
        citations = [Citation(**c) if isinstance(c, dict) else c for c in raw_citations]

        step_results = final_state.get("step_results", [])
        replan_count = int(final_state.get("replan_count", 0))
        agent_invocations = int(final_state.get("agent_invocations_used", 0))

        metadata = AgentRunMetadata(
            request_id=request_id,
            thread_id=thread_id,
            domain_id=domain.domain_id,  # type: ignore[attr-defined]
            tenant_id=active_principal.tenant_id,
            principal_id=active_principal.principal_id,
            route_taken=final_state.get("route", "unknown"),
            intent_category=intent_cat,
            model_profile_used=final_state.get("model_profile_used"),
            tool_name=final_state.get("tool_name"),
            tool_execution_status=final_state.get("tool_execution_status"),
            citations=citations,
            plan_steps_executed=len(step_results),
            replan_count=replan_count,
            agent_invocations=agent_invocations,
            duration_ms=duration_ms,
            token_usage_status=usage_summary.status,
            input_tokens=usage_summary.input_tokens,
            output_tokens=usage_summary.output_tokens,
            total_tokens=usage_summary.total_tokens,
        )

        result = AgentRunResult(
            status=status,
            response=final_state.get("response", "No response generated."),
            metadata=metadata,
        )

        # 5. Persist run to database if db_manager is configured
        if self.db_manager is not None:

            async def _persist_run() -> None:
                assert self.db_manager is not None
                async for session in self.db_manager.get_session():
                    repo = RunRepository(session)
                    await repo.record_run(
                        request_id=request_id,
                        domain_id=domain.domain_id,  # type: ignore[attr-defined]
                        status=status.value,
                        user_message=request.message,
                        response_text=result.response,
                        route_taken=metadata.route_taken,
                        intent_category=metadata.intent_category,
                        tenant_id=active_principal.tenant_id,
                        principal_id=active_principal.principal_id,
                        thread_id=thread_id,
                        model_profile_used=metadata.model_profile_used,
                        tool_name=metadata.tool_name,
                        tool_execution_status=metadata.tool_execution_status,
                    )

            try:
                await run_with_retry(
                    _persist_run,
                    max_attempts=self.db_manager._settings.db_retry_attempts,
                    base_delay_seconds=self.db_manager._settings.db_retry_backoff_seconds,
                    metrics=self.metrics,
                )
            except Exception as exc:
                logger.warning("Failed to persist agent run to database: %s", type(exc).__name__)

        return result
