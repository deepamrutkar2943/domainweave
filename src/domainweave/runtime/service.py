"""Agent Runtime Service — coordinates request lifecycle, graph execution, and persistence."""

from __future__ import annotations

import logging
from uuid import uuid4

from domainweave.agent.graph import build_cognitive_graph
from domainweave.agent.schemas import (
    AgentRunMetadata,
    AgentRunRequest,
    AgentRunResult,
    CognitiveGraphState,
    RunStatus,
)
from domainweave.db.repositories.run_repo import RunRepository
from domainweave.db.session import DatabaseManager
from domainweave.domains.registry import DomainRegistry
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.schemas import Citation
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.tools.audit import AuditSink
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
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
    ) -> None:
        self.domain_registry = domain_registry
        self.model_gateway = model_gateway
        self.tool_registry = tool_registry or ToolRegistry()
        self.tool_executor = tool_executor or ToolExecutor(
            registry=self.tool_registry,
            policy_engine=PolicyEngine(),
            audit_sink=AuditSink(),
        )
        self.db_manager = db_manager
        self.knowledge_store = knowledge_store
        self.graph = build_cognitive_graph(
            model_gateway=self.model_gateway,
            tool_registry=self.tool_registry,
            tool_executor=self.tool_executor,
            knowledge_store=self.knowledge_store,
            retriever=retriever,
        )

    async def execute_run(self, request: AgentRunRequest) -> AgentRunResult:
        """Executes a single cognitive run and persists results."""
        # 1. Resolve and validate domain
        domain = self.domain_registry.get_domain(request.domain_id)

        raw_collections = getattr(domain, "knowledge_collections", [])
        knowledge_collections = (
            list(raw_collections) if isinstance(raw_collections, (list, tuple)) else []
        )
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

        # 2. Build initial graph state
        request_id = str(uuid4())
        initial_state: CognitiveGraphState = {
            "domain_id": domain.domain_id,
            "message": request.message,
            "permitted_profiles": list(domain.permitted_model_profiles),
            "enabled_capabilities": list(domain.enabled_capabilities),
            "knowledge_collections": knowledge_collections,
            "require_citations": require_citations,
            "allow_multi_step": allow_multi_step,
            "max_plan_steps": max_plan_steps,
            "max_tool_calls_per_run": max_tool_calls,
            "max_replan_iterations": max_replan,
            "execution_timeout_seconds": timeout_seconds,
            "request_id": request_id,
        }

        # 3. Execute LangGraph workflow (higher recursion_limit so PlanBudget controls stopping)
        final_state = await self.graph.ainvoke(
            initial_state,
            config={"recursion_limit": 60},
        )

        # 4. Normalize result
        status_str = final_state.get("status", RunStatus.FAILED.value)
        try:
            status = RunStatus(status_str)
        except ValueError:
            status = RunStatus.FAILED

        analysis = final_state.get("analysis", {})
        intent_cat = analysis.get("category", "unknown")

        raw_citations = final_state.get("citations", [])
        citations = [
            Citation(**c) if isinstance(c, dict) else c
            for c in raw_citations
        ]

        step_results = final_state.get("step_results", [])
        replan_count = int(final_state.get("replan_count", 0))

        metadata = AgentRunMetadata(
            domain_id=domain.domain_id,
            route_taken=final_state.get("route", "unknown"),
            intent_category=intent_cat,
            model_profile_used=final_state.get("model_profile_used"),
            tool_name=final_state.get("tool_name"),
            tool_execution_status=final_state.get("tool_execution_status"),
            citations=citations,
            plan_steps_executed=len(step_results),
            replan_count=replan_count,
        )

        result = AgentRunResult(
            status=status,
            response=final_state.get("response", "No response generated."),
            metadata=metadata,
        )

        # 5. Persist run to database if db_manager is configured
        if self.db_manager is not None:
            try:
                async for session in self.db_manager.get_session():
                    repo = RunRepository(session)
                    await repo.record_run(
                        request_id=request_id,
                        domain_id=domain.domain_id,
                        status=status.value,
                        user_message=request.message,
                        response_text=result.response,
                        route_taken=metadata.route_taken,
                        intent_category=metadata.intent_category,
                        model_profile_used=metadata.model_profile_used,
                        tool_name=metadata.tool_name,
                        tool_execution_status=metadata.tool_execution_status,
                    )
            except Exception as exc:
                logger.warning("Failed to persist agent run to database: %s", exc)

        return result
