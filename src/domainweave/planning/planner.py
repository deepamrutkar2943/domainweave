"""LLM-backed Task Planner and Replanner.

Design rules:
- Output is strictly structured (ExecutionPlan / ReplanDecision) and treated
  as untrusted until verified by PlanValidator.
- The planner never sees tool callables, database connections, or secrets —
  only metadata for tools explicitly enabled in the active domain.
- Never invents or registers tools.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from domainweave.core.exceptions import PlanExecutionError
from domainweave.models.gateway import ModelGateway
from domainweave.planning.schemas import (
    ExecutionPlan,
    PlanBudget,
    PlanStep,
    ReplanDecision,
    StepResult,
)
from domainweave.tools.registry import ToolRegistry

logger = logging.getLogger("domainweave.planning.planner")

PLANNER_SYSTEM_PROMPT = """You are a precise Task Planner for an Agentic AI Platform.
Break the user's request into an ordered, minimal execution plan of at most {max_steps} steps
and at most {max_tool_calls} tool calls.

Each step must use one of these step_type values:
- "knowledge_lookup": Search domain knowledge collections. REQUIRED: non-empty `query` string (e.g. "unusual spending policy rules") and optional `collections` from Available Collections.
- "tool_call": Invoke one permitted tool. REQUIRED: `tool_name` matching Permitted Tools and `arguments` matching its input_schema.
- "reasoning": Analyze or synthesize intermediate findings gathered from earlier steps (leave `tool_name` null).

Rules:
1. Only use tools listed under "Permitted Tools". Never invent tool names.
2. Only reference knowledge collections listed under "Available Collections".
3. Always populate `query` on every "knowledge_lookup" step, and always populate `tool_name` and `arguments` on every "tool_call" step.
4. Declare dependencies via `depends_on` using prior step_ids (no cycles).
5. Set a concise `expected_outcome` for every step.
6. For write/state-changing tool calls, provide a deterministic `idempotency_key`.

Permitted Tools:
{tools_description}

Available Collections:
{collections_description}
"""

REPLANNER_SYSTEM_PROMPT = """You are a cautious Replanner for an Agentic AI Platform.
A step in the current execution plan failed or produced incomplete information.
Decide whether execution can safely continue with adjusted remaining steps, or if
execution should stop.

Rules:
1. Total steps across completed + remaining must not exceed {max_steps}.
2. Total tool calls across completed + remaining must not exceed {max_tool_calls}.
3. Do NOT repeat an already-completed write tool with side effects.
4. Only use tools from "Permitted Tools" and collections from "Available Collections".
5. Never reuse step_ids from already completed steps: {completed_step_ids}.
6. Set `should_continue: false` if the failure cannot be recovered safely.

Permitted Tools:
{tools_description}

Available Collections:
{collections_description}
"""


class TaskPlanner:
    """Generates initial multi-step plans and bounded replans via ModelGateway."""

    def __init__(
        self,
        model_gateway: ModelGateway,
        tool_registry: ToolRegistry,
        *,
        profile_name: str = "classification",
    ) -> None:
        self._model_gateway = model_gateway
        self._tool_registry = tool_registry
        self._profile_name = profile_name

    def create_plan(
        self,
        *,
        message: str,
        permitted_profiles: list[str],
        enabled_capabilities: list[str],
        knowledge_collections: list[str],
        budget: PlanBudget,
    ) -> ExecutionPlan:
        """Ask the LLM to produce a structured ExecutionPlan."""
        tools_desc = self._format_tools(enabled_capabilities)
        collections_desc = self._format_collections(knowledge_collections)

        system_prompt = PLANNER_SYSTEM_PROMPT.format(
            max_steps=budget.max_steps,
            max_tool_calls=budget.max_tool_calls,
            tools_description=tools_desc,
            collections_description=collections_desc,
        )

        try:
            model = self._model_gateway.get_chat_model(
                self._profile_name,
                permitted_profiles=permitted_profiles,
            )
            structured_model = model.with_structured_output(ExecutionPlan)
            result = structured_model.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=message),
                ]
            )
            if isinstance(result, ExecutionPlan):
                return result
            if isinstance(result, dict):
                return ExecutionPlan(**result)
            raise PlanExecutionError("Planner returned an unrecognized response format.")
        except PlanExecutionError:
            raise
        except Exception as exc:
            logger.error("Task planning failed: %s", exc)
            raise PlanExecutionError(f"Failed to generate execution plan: {exc}") from exc

    def replan(
        self,
        *,
        goal: str,
        completed_results: list[StepResult],
        failed_step: PlanStep,
        failure_reason: str,
        permitted_profiles: list[str],
        enabled_capabilities: list[str],
        knowledge_collections: list[str],
        budget: PlanBudget,
    ) -> ReplanDecision:
        """Propose adjusted remaining steps after a recoverable step failure."""
        completed_ids = [r.step_id for r in completed_results]
        system_prompt = REPLANNER_SYSTEM_PROMPT.format(
            max_steps=budget.max_steps,
            max_tool_calls=budget.max_tool_calls,
            completed_step_ids=completed_ids,
            tools_description=self._format_tools(enabled_capabilities),
            collections_description=self._format_collections(knowledge_collections),
        )

        completed_summary = "\n".join(
            f"- {r.step_id} ({r.status.value}): output={r.output}, error={r.error_message}"
            for r in completed_results
        )
        user_prompt = (
            f"Goal: {goal}\n\n"
            f"Completed Steps:\n{completed_summary or 'None'}\n\n"
            f"Failed Step: {failed_step.step_id} ({failed_step.description})\n"
            f"Failure Reason: {failure_reason}\n\n"
            "Propose adjusted remaining steps or set should_continue=false."
        )

        try:
            model = self._model_gateway.get_chat_model(
                self._profile_name,
                permitted_profiles=permitted_profiles,
            )
            structured_model = model.with_structured_output(ReplanDecision)
            result = structured_model.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            if isinstance(result, ReplanDecision):
                return result
            if isinstance(result, dict):
                return ReplanDecision(**result)
            raise PlanExecutionError("Replanner returned an unrecognized response format.")
        except PlanExecutionError:
            raise
        except Exception as exc:
            logger.error("Replanning failed: %s", exc)
            raise PlanExecutionError(f"Failed to replan execution: {exc}") from exc

    def _format_tools(self, enabled_capabilities: list[str]) -> str:
        parts: list[str] = []
        for tool_name in enabled_capabilities:
            if self._tool_registry.has_tool(tool_name):
                defn = self._tool_registry.get_definition(tool_name)
                parts.append(
                    f"- {defn.name} (risk={defn.risk_level.value}, "
                    f"requires_approval={defn.requires_approval}): {defn.description}\n"
                    f"  input_schema: {defn.input_schema}"
                )
        return "\n".join(parts) if parts else "None (no tools enabled for this domain)."

    @staticmethod
    def _format_collections(knowledge_collections: list[str]) -> str:
        if not knowledge_collections:
            return "None (no knowledge collections configured)."
        return ", ".join(knowledge_collections)
