"""Domain Operations Agent — tool execution specialist LangGraph subgraph.

Responsibilities:
- Runs inside its own isolated OperationsAgentState.
- Executes capabilities strictly via existing Milestone 4 ToolExecutor
  (which enforces JSON schemas, PolicyEngine, ExecutionPrincipal, and AuditSink).
- Never invokes Python tool callables directly and never bypasses authorization.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from domainweave.agents.schemas import (
    AgentDefinition,
    AgentExecutionLimits,
    AgentExecutionStatus,
    AgentResult,
    AgentTask,
)
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import ExecutionPrincipal
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolExecutionStatus

logger = logging.getLogger("domainweave.agents.specialists.operations")

DOMAIN_OPERATIONS_AGENT_ID = "domain_operations_agent"


class OperationsAgentState(TypedDict, total=False):
    """Isolated internal state for the Domain Operations Agent subgraph."""

    task_id: str
    parent_execution_id: str
    domain_id: str
    principal: dict[str, Any]
    tool_name: str | None
    tool_arguments: dict[str, Any]
    domain_allowed_tools: list[str]
    agent_allowed_tools: list[str]
    idempotency_key: str | None
    executed_idempotency_keys: list[str]
    agent_result: dict[str, Any]


def create_operations_agent_definition(
    *,
    allowed_tool_names: list[str],
) -> AgentDefinition:
    """Return the trusted AgentDefinition for the Domain Operations Agent."""
    return AgentDefinition(
        agent_id=DOMAIN_OPERATIONS_AGENT_ID,
        name="Domain Operations Agent",
        description="Executes authorized domain capabilities strictly through ToolExecutor and PolicyEngine.",
        supported_task_types=["tool_call"],
        permitted_domains=["*"],
        approved_model_profile="classification",
        allowed_tool_names=list(allowed_tool_names),
        enabled=True,
        execution_limits=AgentExecutionLimits(
            max_invocations_per_run=5,
            max_retries=1,
            timeout_seconds=45.0,
        ),
    )


def build_operations_agent_subgraph(
    *,
    tool_registry: ToolRegistry,
    tool_executor: ToolExecutor,
):
    """Compile the Domain Operations Agent as an isolated LangGraph subgraph."""

    def execute_operation(state: OperationsAgentState) -> dict[str, Any]:
        started = time.monotonic()
        task_id = state.get("task_id", "")
        request_id = state.get("parent_execution_id", "")
        domain_id = state.get("domain_id", "")
        tool_name = (state.get("tool_name") or "").strip()
        arguments = dict(state.get("tool_arguments") or {})
        domain_allowed = list(state.get("domain_allowed_tools", []))
        agent_allowed = list(state.get("agent_allowed_tools", []))
        seen_keys = set(state.get("executed_idempotency_keys", []))

        # Defense-in-depth: intersect domain allowlist with agent registration allowlist
        if not tool_name:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.FAILED,
                error_message="Operations task is missing a valid tool_name.",
                metadata={"duration_ms": (time.monotonic() - started) * 1000},
            )
            return {"agent_result": res.model_dump()}

        if agent_allowed and tool_name not in agent_allowed:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.DENIED,
                error_message=(
                    f"Tool '{tool_name}' is not permitted for agent '{DOMAIN_OPERATIONS_AGENT_ID}'."
                ),
                metadata={
                    "tool_name": tool_name,
                    "duration_ms": (time.monotonic() - started) * 1000,
                },
            )
            return {"agent_result": res.model_dump()}

        # Compute deterministic idempotency key for side-effecting operations
        is_side_effecting = False
        if tool_registry.has_tool(tool_name):
            defn = tool_registry.get_definition(tool_name)
            is_side_effecting = defn.risk_level in {RiskLevel.WRITE, RiskLevel.DESTRUCTIVE}

        idem_key = (state.get("idempotency_key") or "").strip() or None
        if idem_key is None and is_side_effecting:
            payload = json.dumps(arguments, sort_keys=True, default=str)
            digest = hashlib.sha256(f"{request_id}:{tool_name}:{payload}".encode()).hexdigest()[:16]
            idem_key = f"auto_{tool_name}_{digest}"

        if idem_key and idem_key in seen_keys:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.SKIPPED,
                structured_result={
                    "note": "Skipped duplicate execution via idempotency guard.",
                },
                metadata={
                    "tool_name": tool_name,
                    "idempotency_key": idem_key,
                    "duration_ms": (time.monotonic() - started) * 1000,
                },
            )
            return {"agent_result": res.model_dump()}

        # Always execute through ToolExecutor (enforces PolicyEngine + schemas + AuditSink)
        effective_allowed = (
            [t for t in domain_allowed if t in agent_allowed] if agent_allowed else domain_allowed
        )
        principal = ExecutionPrincipal.from_dict(state.get("principal"))
        exec_result = tool_executor.execute(
            tool_name=tool_name,
            arguments=arguments,
            domain_id=domain_id,
            domain_allowed_tools=effective_allowed,
            principal=principal,
            request_id=request_id,
        )

        duration_ms = (time.monotonic() - started) * 1000
        meta = {
            "tool_name": tool_name,
            "tool_execution_status": exec_result.status.value,
            "idempotency_key": idem_key,
            "duration_ms": duration_ms,
        }

        if exec_result.status == ToolExecutionStatus.SUCCESS:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.COMPLETED,
                structured_result=exec_result.result or {},
                metadata=meta,
            )
        elif exec_result.status == ToolExecutionStatus.PENDING_APPROVAL:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.PENDING_APPROVAL,
                requires_approval=True,
                error_message=exec_result.error_message or "Tool execution requires approval.",
                metadata=meta,
            )
        elif exec_result.status == ToolExecutionStatus.DENIED:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.DENIED,
                error_message=exec_result.error_message or "Tool execution denied by policy.",
                metadata=meta,
            )
        else:
            res = AgentResult(
                task_id=task_id,
                agent_id=DOMAIN_OPERATIONS_AGENT_ID,
                status=AgentExecutionStatus.FAILED,
                error_message=exec_result.error_message or "Tool execution failed.",
                metadata=meta,
            )

        return {"agent_result": res.model_dump()}

    graph = StateGraph(OperationsAgentState)
    graph.add_node("execute_operation", execute_operation)
    graph.add_edge(START, "execute_operation")
    graph.add_edge("execute_operation", END)

    return graph.compile(checkpointer=None)


def create_operations_agent_runner(
    *,
    tool_registry: ToolRegistry,
    tool_executor: ToolExecutor,
):
    """Wrap the compiled Domain Operations Agent subgraph as an AgentRunner."""
    subgraph = build_operations_agent_subgraph(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
    )

    async def run_operations_agent(task: AgentTask) -> AgentResult:
        ctx = task.context
        initial_input: OperationsAgentState = {
            "task_id": task.task_id,
            "parent_execution_id": task.parent_execution_id,
            "domain_id": task.requesting_domain,
            "principal": dict(ctx.get("principal", {})),
            "tool_name": task.tool_name,
            "tool_arguments": dict(task.tool_arguments),
            "domain_allowed_tools": list(ctx.get("domain_allowed_tools", [])),
            "agent_allowed_tools": list(ctx.get("agent_allowed_tools", [])),
            "idempotency_key": task.idempotency_key,
            "executed_idempotency_keys": list(ctx.get("executed_idempotency_keys", [])),
        }
        final_state = await subgraph.ainvoke(initial_input)
        return AgentResult(**final_state["agent_result"])

    return run_operations_agent
