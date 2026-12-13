"""Agent Dispatcher — executes validated specialist AgentTasks with timeouts and audit."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time

from domainweave.agents.registry import AgentRegistry
from domainweave.agents.schemas import (
    AgentExecutionStatus,
    AgentResult,
    AgentTask,
)
from domainweave.core.exceptions import AgentDelegationError
from domainweave.tools.audit import AuditEvent, AuditEventType, AuditSink

logger = logging.getLogger("domainweave.agents.dispatcher")


class AgentDispatcher:
    """Dispatches validated AgentTasks to registered specialists safely."""

    def __init__(
        self,
        agent_registry: AgentRegistry,
        audit_sink: AuditSink,
    ) -> None:
        self._registry = agent_registry
        self._audit_sink = audit_sink

    async def dispatch(
        self,
        task: AgentTask,
        *,
        domain_allowed_agents: list[str],
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        max_delegation_depth: int,
    ) -> AgentResult:
        """Validate, execute with timeout, audit, and validate the AgentResult."""
        started = time.monotonic()

        # 1. Re-validate delegation at the execution boundary
        try:
            defn = self._registry.validate_delegation(
                task,
                domain_allowed_agents=domain_allowed_agents,
                domain_allowed_tools=domain_allowed_tools,
                domain_allowed_collections=domain_allowed_collections,
                max_delegation_depth=max_delegation_depth,
            )
        except AgentDelegationError as exc:
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.AGENT_VALIDATION_ERROR,
                    request_id=task.parent_execution_id,
                    domain_id=task.requesting_domain,
                    tool_name=f"agent:{task.assigned_agent_id}",
                    agent_id=task.assigned_agent_id,
                    task_id=task.task_id,
                    decision="deny",
                    execution_status=AgentExecutionStatus.DENIED.value,
                    metadata={"reason": str(exc)},
                )
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=task.assigned_agent_id,
                status=AgentExecutionStatus.DENIED,
                error_message=str(exc),
                metadata={"validation_passed": False},
            )

        self._audit_sink.record(
            AuditEvent(
                event_type=AuditEventType.AGENT_DELEGATION,
                request_id=task.parent_execution_id,
                domain_id=task.requesting_domain,
                tool_name=f"agent:{defn.agent_id}",
                agent_id=defn.agent_id,
                task_id=task.task_id,
                decision="allow",
                metadata={
                    "step_id": task.step_id,
                    "step_type": task.step_type,
                    "delegation_depth": task.delegation_depth,
                },
            )
        )

        # 2. Invoke registered specialist under execution timeout
        _, runner = self._registry.get(defn.agent_id)
        try:
            maybe_coro = runner(task)
            if inspect.isawaitable(maybe_coro):
                raw_result = await asyncio.wait_for(
                    maybe_coro,
                    timeout=defn.execution_limits.timeout_seconds,
                )
            else:
                raw_result = maybe_coro
        except asyncio.TimeoutError:
            duration_ms = (time.monotonic() - started) * 1000
            self._record_result_audit(
                task=task,
                agent_id=defn.agent_id,
                status=AgentExecutionStatus.TIMEOUT.value,
                duration_ms=duration_ms,
                requires_approval=False,
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=defn.agent_id,
                status=AgentExecutionStatus.TIMEOUT,
                error_message=(
                    f"Agent '{defn.agent_id}' timed out after "
                    f"{defn.execution_limits.timeout_seconds}s."
                ),
                metadata={"duration_ms": duration_ms},
            )
        except Exception as exc:
            duration_ms = (time.monotonic() - started) * 1000
            logger.error(
                "Specialist '%s' failed unexpectedly: %s", defn.agent_id, type(exc).__name__
            )
            self._record_result_audit(
                task=task,
                agent_id=defn.agent_id,
                status=AgentExecutionStatus.FAILED.value,
                duration_ms=duration_ms,
                requires_approval=False,
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=defn.agent_id,
                status=AgentExecutionStatus.FAILED,
                error_message="Specialist execution failed safely.",
                metadata={"duration_ms": duration_ms},
            )

        # 3. Validate AgentResult contract
        duration_ms = (time.monotonic() - started) * 1000
        try:
            validated = (
                raw_result
                if isinstance(raw_result, AgentResult)
                else AgentResult.model_validate(raw_result)
            )
        except Exception as exc:
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.AGENT_VALIDATION_ERROR,
                    request_id=task.parent_execution_id,
                    domain_id=task.requesting_domain,
                    tool_name=f"agent:{defn.agent_id}",
                    agent_id=defn.agent_id,
                    task_id=task.task_id,
                    execution_status=AgentExecutionStatus.FAILED.value,
                    duration_ms=duration_ms,
                    metadata={"reason": f"Invalid AgentResult schema: {exc}"},
                )
            )
            return AgentResult(
                task_id=task.task_id,
                agent_id=defn.agent_id,
                status=AgentExecutionStatus.FAILED,
                error_message="Specialist returned an invalid or incomplete result.",
                metadata={"validation_passed": False, "duration_ms": duration_ms},
            )

        self._record_result_audit(
            task=task,
            agent_id=defn.agent_id,
            status=validated.status.value,
            duration_ms=duration_ms,
            requires_approval=validated.requires_approval,
        )
        return validated

    async def dispatch_batch(
        self,
        tasks: list[AgentTask],
        *,
        domain_allowed_agents: list[str],
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        max_delegation_depth: int,
        run_in_parallel: bool = False,
    ) -> list[AgentResult]:
        """Execute a single task sequentially or a safe read-only batch concurrently."""
        if not tasks:
            return []

        if run_in_parallel and len(tasks) > 1:
            coros = [
                self.dispatch(
                    t,
                    domain_allowed_agents=domain_allowed_agents,
                    domain_allowed_tools=domain_allowed_tools,
                    domain_allowed_collections=domain_allowed_collections,
                    max_delegation_depth=max_delegation_depth,
                )
                for t in tasks
            ]
            return list(await asyncio.gather(*coros))

        results: list[AgentResult] = []
        for task in tasks:
            results.append(
                await self.dispatch(
                    task,
                    domain_allowed_agents=domain_allowed_agents,
                    domain_allowed_tools=domain_allowed_tools,
                    domain_allowed_collections=domain_allowed_collections,
                    max_delegation_depth=max_delegation_depth,
                )
            )
        return results

    def _record_result_audit(
        self,
        *,
        task: AgentTask,
        agent_id: str,
        status: str,
        duration_ms: float,
        requires_approval: bool,
    ) -> None:
        self._audit_sink.record(
            AuditEvent(
                event_type=AuditEventType.AGENT_RESULT,
                request_id=task.parent_execution_id,
                domain_id=task.requesting_domain,
                tool_name=f"agent:{agent_id}",
                agent_id=agent_id,
                task_id=task.task_id,
                execution_status=status,
                requires_approval=requires_approval,
                duration_ms=duration_ms,
                metadata={"step_id": task.step_id},
            )
        )
