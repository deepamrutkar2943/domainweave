"""Central Supervisor for controlled specialist selection and task fan-out.

Design rules:
- Uses deterministic capability matching against AgentRegistry + domain.allowed_agents.
- Never invents agent IDs, expands domain permissions, or bypasses PolicyEngine.
- Batches independent READ_ONLY / knowledge_lookup steps for concurrent execution
  only when allow_parallel_agents=True; side-effectful WRITE/DESTRUCTIVE/approval
  steps always execute strictly one at a time.
"""

from __future__ import annotations

import logging
from typing import Any

from domainweave.agents.registry import AgentRegistry
from domainweave.agents.schemas import AgentDefinition, AgentTask
from domainweave.core.exceptions import AgentDelegationError
from domainweave.planning.schemas import (
    ExecutionPlan,
    PlanStep,
    StepResult,
    StepStatus,
    StepType,
)
from domainweave.tools.policy import ExecutionPrincipal
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel

logger = logging.getLogger("domainweave.agents.supervisor")


class AgentSupervisor:
    """Coordinates specialist delegation for validated ExecutionPlans."""

    def __init__(
        self,
        *,
        agent_registry: AgentRegistry,
        tool_registry: ToolRegistry,
    ) -> None:
        self._agent_registry = agent_registry
        self._tool_registry = tool_registry

    def select_ready_steps(
        self,
        plan: ExecutionPlan,
        existing_results: list[StepResult],
    ) -> list[PlanStep]:
        """Return all unattempted PlanSteps whose dependencies have completed/skipped."""
        attempted_ids = {r.step_id for r in existing_results}
        succeeded_ids = {
            r.step_id
            for r in existing_results
            if r.status in {StepStatus.COMPLETED, StepStatus.SKIPPED}
        }
        ready: list[PlanStep] = []
        for step in plan.steps:
            if step.step_id in attempted_ids:
                continue
            if all(dep in succeeded_ids for dep in step.depends_on):
                ready.append(step)
        return ready

    def select_specialist(
        self,
        step: PlanStep,
        *,
        domain_id: str,
        domain_allowed_agents: list[str],
    ) -> AgentDefinition:
        """Deterministically pick an authorized specialist for the given PlanStep."""
        permitted = self._agent_registry.list_permitted_agents(
            domain_id=domain_id,
            domain_allowed_agents=domain_allowed_agents,
        )
        candidates = [
            defn
            for defn in permitted
            if not defn.supported_task_types or step.step_type.value in defn.supported_task_types
        ]

        if step.step_type == StepType.TOOL_CALL and step.tool_name:
            candidates = [
                defn
                for defn in candidates
                if defn.allowed_tool_names and step.tool_name in defn.allowed_tool_names
            ]

        if not candidates:
            raise AgentDelegationError(
                f"No permitted specialist agent is available in domain '{domain_id}' "
                f"for step '{step.step_id}' ({step.step_type.value})."
            )

        return candidates[0]

    def is_parallel_safe(self, step: PlanStep) -> bool:
        """True only for read-only / non-approval steps safe for concurrent execution."""
        if step.step_type == StepType.KNOWLEDGE_LOOKUP:
            return True
        if step.step_type == StepType.TOOL_CALL and step.tool_name:
            if not self._tool_registry.has_tool(step.tool_name):
                return False
            defn = self._tool_registry.get_definition(step.tool_name)
            return defn.risk_level == RiskLevel.READ_ONLY and not defn.requires_approval
        return False

    def prepare_batch(
        self,
        *,
        ready_steps: list[PlanStep],
        allow_parallel_agents: bool,
        remaining_invocation_budget: int,
    ) -> tuple[list[PlanStep], bool]:
        """Select either a safe parallel batch or a single sequential step."""
        if not ready_steps or remaining_invocation_budget <= 0:
            return [], False

        if allow_parallel_agents:
            safe_steps = [s for s in ready_steps if self.is_parallel_safe(s)]
            if len(safe_steps) > 1:
                return safe_steps[:remaining_invocation_budget], True

        return [ready_steps[0]], False

    @staticmethod
    def build_task(
        *,
        step: PlanStep,
        specialist: AgentDefinition,
        parent_execution_id: str,
        domain_id: str,
        permitted_profiles: list[str],
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        executed_idempotency_keys: list[str],
        principal: ExecutionPrincipal | None = None,
    ) -> AgentTask:
        """Create a minimal, scoped AgentTask for one specialist invocation."""
        scoped_context: dict[str, Any] = {
            "permitted_profiles": list(permitted_profiles),
            "approved_model_profile": specialist.approved_model_profile,
        }
        if principal is not None:
            scoped_context["principal"] = principal.to_dict()
            scoped_context["tenant_id"] = principal.tenant_id
        if step.step_type == StepType.KNOWLEDGE_LOOKUP:
            scoped_context["domain_allowed_collections"] = list(domain_allowed_collections)
            expected_output_type = "knowledge_evidence"
        else:
            scoped_context["domain_allowed_tools"] = list(domain_allowed_tools)
            scoped_context["agent_allowed_tools"] = list(specialist.allowed_tool_names)
            scoped_context["executed_idempotency_keys"] = list(executed_idempotency_keys)
            expected_output_type = "tool_execution"

        return AgentTask(
            task_id=f"{parent_execution_id}:{step.step_id}",
            parent_execution_id=parent_execution_id,
            requesting_domain=domain_id,
            assigned_agent_id=specialist.agent_id,
            task_description=step.description,
            step_id=step.step_id,
            step_type=step.step_type.value,
            tool_name=step.tool_name,
            tool_arguments=dict(step.arguments),
            query=step.query,
            collections=list(step.collections),
            context=scoped_context,
            expected_output_type=expected_output_type,
            idempotency_key=step.idempotency_key,
            delegation_depth=1,
        )
