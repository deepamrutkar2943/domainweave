"""Deterministic Plan Validator for multi-step ExecutionPlans.

Every plan produced by the LLM TaskPlanner MUST pass PlanValidator
before any step is executed.

Validation checks:
1. Step count within budget.max_steps.
2. Unique step IDs and cycle-free dependency graph (DAG).
3. Tool-call count within budget.max_tool_calls.
4. All tool_call steps reference registered, enabled, domain-allowed tools
   and satisfy the tool's JSON input_schema.
5. All knowledge_lookup steps have a non-empty query and only target
   collections configured on the active domain.
6. Reasoning steps do not smuggle tool_name invocations.
"""

from __future__ import annotations

from collections import deque

import jsonschema

from domainweave.core.exceptions import PlanValidationError, ToolRegistryError
from domainweave.planning.schemas import (
    ExecutionPlan,
    PlanBudget,
    PlanStep,
    StepType,
)
from domainweave.tools.registry import ToolRegistry


class PlanValidator:
    """Validates LLM-proposed ExecutionPlans against platform policies and budgets."""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self._tool_registry = tool_registry

    def validate_plan(
        self,
        plan: ExecutionPlan,
        *,
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        budget: PlanBudget,
    ) -> None:
        """Validate a complete initial ExecutionPlan.

        Raises:
            PlanValidationError: If any structural, policy, or budget rule fails.
        """
        if not plan.steps:
            raise PlanValidationError("Execution plan must contain at least one step.")

        if len(plan.steps) > budget.max_steps:
            raise PlanValidationError(
                f"Execution plan has {len(plan.steps)} steps, exceeding "
                f"max_steps budget of {budget.max_steps}."
            )

        self._validate_unique_ids(plan.steps)
        self._validate_dag(plan.steps, precompleted_ids=set())
        self._validate_steps_semantics(
            steps=plan.steps,
            domain_allowed_tools=domain_allowed_tools,
            domain_allowed_collections=domain_allowed_collections,
            max_allowed_tool_calls=budget.max_tool_calls,
        )

    def validate_replan(
        self,
        new_steps: list[PlanStep],
        *,
        completed_step_ids: set[str],
        tool_calls_used: int,
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        budget: PlanBudget,
    ) -> None:
        """Validate replacement steps proposed during replanning."""
        if not new_steps:
            raise PlanValidationError("Replan must provide at least one step to continue.")

        total_steps = len(completed_step_ids) + len(new_steps)
        if total_steps > budget.max_steps:
            raise PlanValidationError(
                f"Replan brings total steps to {total_steps}, exceeding "
                f"max_steps budget of {budget.max_steps}."
            )

        self._validate_unique_ids(new_steps, forbidden_ids=completed_step_ids)
        self._validate_dag(new_steps, precompleted_ids=completed_step_ids)

        remaining_tool_budget = max(0, budget.max_tool_calls - tool_calls_used)
        self._validate_steps_semantics(
            steps=new_steps,
            domain_allowed_tools=domain_allowed_tools,
            domain_allowed_collections=domain_allowed_collections,
            max_allowed_tool_calls=remaining_tool_budget,
        )

    @staticmethod
    def _validate_unique_ids(
        steps: list[PlanStep],
        *,
        forbidden_ids: set[str] | None = None,
    ) -> None:
        seen: set[str] = set()
        forbidden = forbidden_ids or set()
        for step in steps:
            if step.step_id in forbidden:
                raise PlanValidationError(
                    f"Step ID '{step.step_id}' was already executed and cannot be reused."
                )
            if step.step_id in seen:
                raise PlanValidationError(
                    f"Duplicate step_id '{step.step_id}' found in execution plan."
                )
            seen.add(step.step_id)

    @staticmethod
    def _validate_dag(steps: list[PlanStep], *, precompleted_ids: set[str]) -> None:
        """Verify all dependencies exist and contain no cycles (Kahn's algorithm)."""
        step_ids = {s.step_id for s in steps}
        valid_targets = step_ids | precompleted_ids

        in_degree: dict[str, int] = {s.step_id: 0 for s in steps}
        dependents: dict[str, list[str]] = {s.step_id: [] for s in steps}

        for step in steps:
            for dep in step.depends_on:
                if dep == step.step_id:
                    raise PlanValidationError(
                        f"Step '{step.step_id}' cannot depend on itself."
                    )
                if dep not in valid_targets:
                    raise PlanValidationError(
                        f"Step '{step.step_id}' depends on unknown step '{dep}'."
                    )
                if dep in step_ids:
                    in_degree[step.step_id] += 1
                    dependents[dep].append(step.step_id)

        queue = deque([sid for sid, deg in in_degree.items() if deg == 0])
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(steps):
            raise PlanValidationError("Execution plan contains a dependency cycle.")

    def _validate_steps_semantics(
        self,
        *,
        steps: list[PlanStep],
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        max_allowed_tool_calls: int,
    ) -> None:
        tool_calls = 0

        for step in steps:
            if step.step_type == StepType.TOOL_CALL:
                tool_calls += 1
                if tool_calls > max_allowed_tool_calls:
                    raise PlanValidationError(
                        f"Plan requests {tool_calls} tool call(s), exceeding remaining "
                        f"budget of {max_allowed_tool_calls}."
                    )
                self._validate_tool_step(step, domain_allowed_tools)

            elif step.step_type == StepType.KNOWLEDGE_LOOKUP:
                self._validate_knowledge_step(step, domain_allowed_collections)

            elif step.step_type == StepType.REASONING and step.tool_name:
                raise PlanValidationError(
                    f"Reasoning step '{step.step_id}' must not specify tool_name '{step.tool_name}'."
                )

    def _validate_tool_step(
        self,
        step: PlanStep,
        domain_allowed_tools: list[str],
    ) -> None:
        if not step.tool_name or not step.tool_name.strip():
            raise PlanValidationError(
                f"Tool step '{step.step_id}' is missing a valid tool_name."
            )

        tool_name = step.tool_name.strip()
        if tool_name not in domain_allowed_tools:
            raise PlanValidationError(
                f"Tool '{tool_name}' in step '{step.step_id}' is not allowed in the active domain."
            )

        try:
            defn = self._tool_registry.get_definition(tool_name)
        except ToolRegistryError as exc:
            raise PlanValidationError(
                f"Tool '{tool_name}' in step '{step.step_id}' is not registered."
            ) from exc

        if not defn.enabled:
            raise PlanValidationError(
                f"Tool '{tool_name}' in step '{step.step_id}' is disabled."
            )

        try:
            jsonschema.validate(instance=step.arguments, schema=defn.input_schema)
        except jsonschema.ValidationError as exc:
            raise PlanValidationError(
                f"Invalid arguments for tool '{tool_name}' in step '{step.step_id}': {exc.message}"
            ) from exc

    @staticmethod
    def _validate_knowledge_step(
        step: PlanStep,
        domain_allowed_collections: list[str],
    ) -> None:
        if not step.query or not step.query.strip():
            raise PlanValidationError(
                f"Knowledge lookup step '{step.step_id}' must provide a non-empty query."
            )
        if not domain_allowed_collections:
            raise PlanValidationError(
                f"Knowledge lookup step '{step.step_id}' requested, but active domain "
                "has no knowledge_collections configured."
            )
        if step.collections:
            unauthorized = [c for c in step.collections if c not in domain_allowed_collections]
            if unauthorized:
                raise PlanValidationError(
                    f"Step '{step.step_id}' references unauthorized knowledge collections: "
                    f"{unauthorized}."
                )
