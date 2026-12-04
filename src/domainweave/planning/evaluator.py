"""Outcome Evaluator for executed plan steps.

Deterministic safety checks always run first:
- PENDING_APPROVAL and DENIED immediately halt without replanning.
- FAILED triggers replanning (subject to remaining replan budget).
- COMPLETED / SKIPPED steps check whether remaining steps remain or optionally
  verify expected_outcome using a structured LLM check.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from domainweave.models.gateway import ModelGateway
from domainweave.planning.schemas import (
    PlanStep,
    StepEvaluation,
    StepResult,
    StepStatus,
)

logger = logging.getLogger("domainweave.planning.evaluator")

EVALUATOR_SYSTEM_PROMPT = """You are a strict Outcome Evaluator.
Determine whether the step result satisfied the step's expected_outcome.
Output JSON matching StepEvaluation:
- step_id: The step ID evaluated
- achieved_expected_outcome: true or false
- goal_satisfied: true if no further work is needed, else false
- should_replan: true if the step failed to produce usable data and another approach is needed
- reason: One concise sentence explaining your judgment
"""


class OutcomeEvaluator:
    """Assesses step results and decides next orchestration action."""

    def __init__(
        self,
        model_gateway: ModelGateway | None = None,
        *,
        use_llm_evaluation: bool = False,
        profile_name: str = "classification",
    ) -> None:
        self._model_gateway = model_gateway
        self._use_llm_evaluation = use_llm_evaluation
        self._profile_name = profile_name

    def evaluate(
        self,
        *,
        goal: str,
        step: PlanStep,
        step_result: StepResult,
        has_remaining_steps: bool,
        permitted_profiles: list[str] | None = None,
    ) -> StepEvaluation:
        """Evaluate whether the step met its expected outcome."""
        # 1. Terminal authorization / approval gates never replan
        if step_result.status == StepStatus.PENDING_APPROVAL:
            return StepEvaluation(
                step_id=step.step_id,
                achieved_expected_outcome=False,
                goal_satisfied=False,
                should_replan=False,
                reason=step_result.error_message or "Paused pending human approval.",
            )

        if step_result.status == StepStatus.DENIED:
            return StepEvaluation(
                step_id=step.step_id,
                achieved_expected_outcome=False,
                goal_satisfied=False,
                should_replan=False,
                reason=step_result.error_message or "Blocked by security policy.",
            )

        # 2. Failed step -> candidate for bounded replanning
        if step_result.status == StepStatus.FAILED:
            return StepEvaluation(
                step_id=step.step_id,
                achieved_expected_outcome=False,
                goal_satisfied=False,
                should_replan=True,
                reason=step_result.error_message or "Step failed to execute.",
            )

        # 3. Optional LLM outcome verification for completed steps
        if (
            self._use_llm_evaluation
            and self._model_gateway is not None
            and step_result.status == StepStatus.COMPLETED
        ):
            llm_eval = self._evaluate_with_llm(
                goal=goal,
                step=step,
                step_result=step_result,
                has_remaining_steps=has_remaining_steps,
                permitted_profiles=permitted_profiles or [],
            )
            if llm_eval is not None:
                return llm_eval

        # 4. Deterministic completion check
        return StepEvaluation(
            step_id=step.step_id,
            achieved_expected_outcome=True,
            goal_satisfied=not has_remaining_steps,
            should_replan=False,
            reason="Step completed successfully.",
        )

    def _evaluate_with_llm(
        self,
        *,
        goal: str,
        step: PlanStep,
        step_result: StepResult,
        has_remaining_steps: bool,
        permitted_profiles: list[str],
    ) -> StepEvaluation | None:
        assert self._model_gateway is not None
        try:
            model = self._model_gateway.get_chat_model(
                self._profile_name,
                permitted_profiles=permitted_profiles,
            )
            structured = model.with_structured_output(StepEvaluation)
            prompt = (
                f"Overall Goal: {goal}\n"
                f"Step ID: {step.step_id}\n"
                f"Expected Outcome: {step.expected_outcome}\n"
                f"Actual Output: {step_result.output}\n"
                f"More Steps Planned: {has_remaining_steps}"
            )
            result = structured.invoke(
                [
                    SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(result, StepEvaluation):
                return result
            if isinstance(result, dict):
                return StepEvaluation(**result)
        except Exception as exc:
            logger.warning("LLM outcome evaluation failed; using deterministic check: %s", exc)
        return None
