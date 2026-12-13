"""Unit tests for AgentSupervisor and AgentDispatcher."""

from __future__ import annotations

import asyncio

import pytest

from domainweave.agents.dispatcher import AgentDispatcher
from domainweave.agents.registry import AgentRegistry
from domainweave.agents.schemas import (
    AgentDefinition,
    AgentExecutionLimits,
    AgentExecutionStatus,
    AgentResult,
    AgentTask,
)
from domainweave.agents.supervisor import AgentSupervisor
from domainweave.core.exceptions import AgentDelegationError
from domainweave.planning.schemas import PlanStep, StepType
from domainweave.tools.audit import AuditEventType, AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.registry import ToolRegistry


class TestSupervisorAndDispatcher:
    @pytest.mark.asyncio
    async def test_dispatcher_handles_timeout_invalid_result_and_audit(self) -> None:
        registry = AgentRegistry()
        sink = AuditSink()
        dispatcher = AgentDispatcher(agent_registry=registry, audit_sink=sink)

        async def slow_runner(task: AgentTask) -> AgentResult:
            await asyncio.sleep(0.5)
            return AgentResult(
                task_id=task.task_id,
                agent_id=task.assigned_agent_id,
                status=AgentExecutionStatus.COMPLETED,
            )

        registry.register(
            AgentDefinition(
                agent_id="slow_agent",
                name="Slow",
                description="Times out.",
                supported_task_types=["knowledge_lookup"],
                permitted_domains=["banking"],
                approved_model_profile="general_response",
                execution_limits=AgentExecutionLimits(timeout_seconds=0.05),
            ),
            slow_runner,
        )
        registry.register(
            AgentDefinition(
                agent_id="broken_schema_agent",
                name="Broken",
                description="Returns malformed output.",
                supported_task_types=["knowledge_lookup"],
                permitted_domains=["banking"],
                approved_model_profile="general_response",
            ),
            lambda task: {"not_a_valid": "agent_result"},  # type: ignore[arg-type, return-value]
        )

        # 1. Timeout handling
        timeout_res = await dispatcher.dispatch(
            AgentTask(
                task_id="t_timeout",
                parent_execution_id="req_10",
                requesting_domain="banking",
                assigned_agent_id="slow_agent",
                task_description="Slow query",
                step_type="knowledge_lookup",
            ),
            domain_allowed_agents=["slow_agent", "broken_schema_agent"],
            domain_allowed_tools=[],
            domain_allowed_collections=[],
            max_delegation_depth=1,
        )
        assert timeout_res.status == AgentExecutionStatus.TIMEOUT

        # 2. Invalid specialist result rejected cleanly
        invalid_res = await dispatcher.dispatch(
            AgentTask(
                task_id="t_bad_schema",
                parent_execution_id="req_10",
                requesting_domain="banking",
                assigned_agent_id="broken_schema_agent",
                task_description="Bad output",
                step_type="knowledge_lookup",
            ),
            domain_allowed_agents=["slow_agent", "broken_schema_agent"],
            domain_allowed_tools=[],
            domain_allowed_collections=[],
            max_delegation_depth=1,
        )
        assert invalid_res.status == AgentExecutionStatus.FAILED
        assert "invalid" in (invalid_res.error_message or "").lower()

        # 3. Unknown / unpermitted delegation denied and audited
        denied_res = await dispatcher.dispatch(
            AgentTask(
                task_id="t_denied",
                parent_execution_id="req_10",
                requesting_domain="banking",
                assigned_agent_id="unregistered_agent",
                task_description="Invalid",
                step_type="knowledge_lookup",
            ),
            domain_allowed_agents=["slow_agent"],
            domain_allowed_tools=[],
            domain_allowed_collections=[],
            max_delegation_depth=1,
        )
        assert denied_res.status == AgentExecutionStatus.DENIED

        event_types = [e.event_type for e in sink.events]
        assert AuditEventType.AGENT_DELEGATION in event_types
        assert AuditEventType.AGENT_RESULT in event_types
        assert AuditEventType.AGENT_VALIDATION_ERROR in event_types

    def test_supervisor_parallel_safety_and_selection(self) -> None:
        tool_registry = ToolRegistry()
        register_demo_banking_tools(tool_registry)
        agent_registry = AgentRegistry()
        agent_registry.register(
            AgentDefinition(
                agent_id="knowledge_research_agent",
                name="Knowledge",
                description="RAG",
                supported_task_types=["knowledge_lookup"],
                permitted_domains=["banking"],
                approved_model_profile="general_response",
            ),
            lambda t: AgentResult(
                task_id=t.task_id,
                agent_id=t.assigned_agent_id,
                status=AgentExecutionStatus.COMPLETED,
            ),
        )
        agent_registry.register(
            AgentDefinition(
                agent_id="domain_operations_agent",
                name="Ops",
                description="Tools",
                supported_task_types=["tool_call"],
                permitted_domains=["banking"],
                approved_model_profile="classification",
                allowed_tool_names=["list_recent_transactions", "flag_suspicious_transaction"],
            ),
            lambda t: AgentResult(
                task_id=t.task_id,
                agent_id=t.assigned_agent_id,
                status=AgentExecutionStatus.COMPLETED,
            ),
        )

        supervisor = AgentSupervisor(agent_registry=agent_registry, tool_registry=tool_registry)

        read_step = PlanStep(
            step_id="s1",
            step_type=StepType.TOOL_CALL,
            description="Read txns",
            tool_name="list_recent_transactions",
            expected_outcome="Done",
        )
        rag_step = PlanStep(
            step_id="s2",
            step_type=StepType.KNOWLEDGE_LOOKUP,
            description="Read policy",
            query="threshold",
            expected_outcome="Done",
        )
        write_step = PlanStep(
            step_id="s3",
            step_type=StepType.TOOL_CALL,
            description="Flag txn",
            tool_name="flag_suspicious_transaction",
            expected_outcome="Done",
        )

        # Read-only tool + knowledge lookup run safely in parallel
        batch, is_parallel = supervisor.prepare_batch(
            ready_steps=[read_step, rag_step, write_step],
            allow_parallel_agents=True,
            remaining_invocation_budget=5,
        )
        assert is_parallel is True
        assert [s.step_id for s in batch] == ["s1", "s2"]

        # Domain without agent allowlist rejects specialist selection
        with pytest.raises(AgentDelegationError, match="No permitted specialist"):
            supervisor.select_specialist(
                rag_step,
                domain_id="banking",
                domain_allowed_agents=[],
            )
