"""Unit tests for the Agent Registry and delegation validation."""

from __future__ import annotations

import pytest

from domainweave.agents.registry import AgentRegistry
from domainweave.agents.schemas import (
    AgentDefinition,
    AgentExecutionLimits,
    AgentExecutionStatus,
    AgentResult,
    AgentTask,
)
from domainweave.core.exceptions import AgentDelegationError, AgentRegistryError


def make_agent_defn(
    agent_id: str = "research_agent",
    *,
    supported_task_types: list[str] | None = None,
    permitted_domains: list[str] | None = None,
    allowed_tool_names: list[str] | None = None,
    enabled: bool = True,
) -> AgentDefinition:
    return AgentDefinition(
        agent_id=agent_id,
        name="Test Agent",
        description="A specialist agent for testing.",
        supported_task_types=supported_task_types or ["knowledge_lookup"],
        permitted_domains=permitted_domains if permitted_domains is not None else ["banking"],
        approved_model_profile="general_response",
        allowed_tool_names=allowed_tool_names or [],
        enabled=enabled,
        execution_limits=AgentExecutionLimits(max_invocations_per_run=5, timeout_seconds=10.0),
    )


def dummy_runner(task: AgentTask) -> AgentResult:
    return AgentResult(
        task_id=task.task_id,
        agent_id=task.assigned_agent_id,
        status=AgentExecutionStatus.COMPLETED,
    )


class TestAgentRegistry:
    def test_register_and_retrieve_without_exposing_runner_in_definition(self) -> None:
        registry = AgentRegistry()
        defn = make_agent_defn("knowledge_research_agent")
        registry.register(defn, dummy_runner)

        assert registry.has_agent("knowledge_research_agent") is True
        assert registry.list_agents() == ["knowledge_research_agent"]
        meta = registry.get_definition("knowledge_research_agent")
        assert isinstance(meta, AgentDefinition)
        assert not callable(meta)

    def test_rejects_duplicate_and_unknown_agents(self) -> None:
        registry = AgentRegistry()
        defn = make_agent_defn("dup_agent")
        registry.register(defn, dummy_runner)

        with pytest.raises(AgentRegistryError, match="already registered"):
            registry.register(defn, dummy_runner)

        with pytest.raises(AgentRegistryError, match="not registered"):
            registry.get("missing_agent")

        with pytest.raises(AgentRegistryError, match="callable"):
            registry.register(make_agent_defn("bad_runner"), "not_callable")  # type: ignore[arg-type]

    def test_validate_delegation_enforces_domain_depth_and_readonly_tools(self) -> None:
        registry = AgentRegistry()
        registry.register(
            make_agent_defn(
                "knowledge_research_agent",
                supported_task_types=["knowledge_lookup"],
                permitted_domains=["banking"],
                allowed_tool_names=[],
            ),
            dummy_runner,
        )

        # Valid delegation passes
        valid_task = AgentTask(
            task_id="t1",
            parent_execution_id="req_1",
            requesting_domain="banking",
            assigned_agent_id="knowledge_research_agent",
            task_description="Lookup policy.",
            step_type="knowledge_lookup",
            query="spending limit",
            collections=["banking_policies"],
            delegation_depth=1,
        )
        registry.validate_delegation(
            valid_task,
            domain_allowed_agents=["knowledge_research_agent"],
            domain_allowed_tools=[],
            domain_allowed_collections=["banking_policies"],
            max_delegation_depth=1,
        )

        # Exceeding depth rejected
        deep_task = valid_task.model_copy(update={"delegation_depth": 2})
        with pytest.raises(AgentDelegationError, match="depth"):
            registry.validate_delegation(
                deep_task,
                domain_allowed_agents=["knowledge_research_agent"],
                domain_allowed_tools=[],
                domain_allowed_collections=["banking_policies"],
                max_delegation_depth=1,
            )

        # Unlisted domain rejected
        wrong_domain_task = valid_task.model_copy(update={"requesting_domain": "general"})
        with pytest.raises(AgentDelegationError, match="does not permit domain"):
            registry.validate_delegation(
                wrong_domain_task,
                domain_allowed_agents=["knowledge_research_agent"],
                domain_allowed_tools=[],
                domain_allowed_collections=["banking_policies"],
                max_delegation_depth=1,
            )

        # Read-only agent cannot invoke tools even if task_type matches
        registry.register(
            make_agent_defn(
                "readonly_op_agent",
                supported_task_types=["tool_call"],
                permitted_domains=["*"],
                allowed_tool_names=[],
            ),
            dummy_runner,
        )
        tool_task = AgentTask(
            task_id="t2",
            parent_execution_id="req_1",
            requesting_domain="banking",
            assigned_agent_id="readonly_op_agent",
            task_description="Try tool.",
            step_type="tool_call",
            tool_name="list_recent_transactions",
        )
        with pytest.raises(AgentDelegationError, match="read-only"):
            registry.validate_delegation(
                tool_task,
                domain_allowed_agents=["readonly_op_agent"],
                domain_allowed_tools=["list_recent_transactions"],
                domain_allowed_collections=[],
                max_delegation_depth=1,
            )
