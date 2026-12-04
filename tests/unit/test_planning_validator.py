"""Unit tests for deterministic PlanValidator checks."""

from __future__ import annotations

import pytest

from domainweave.core.exceptions import PlanValidationError
from domainweave.planning.schemas import ExecutionPlan, PlanBudget, PlanStep, StepType
from domainweave.planning.validator import PlanValidator
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_demo_banking_tools(registry)
    registry.register(
        ToolDefinition(
            name="disabled_tool",
            description="Disabled tool for testing.",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            risk_level=RiskLevel.READ_ONLY,
            enabled=False,
        ),
        lambda args: {},
    )
    return registry


class TestPlanValidator:
    def test_valid_dag_plan_passes(self) -> None:
        validator = PlanValidator(make_registry())
        plan = ExecutionPlan(
            goal="Check spending against policy.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Fetch transactions.",
                    tool_name="list_recent_transactions",
                    arguments={"limit": 5},
                    expected_outcome="Recent transactions retrieved.",
                ),
                PlanStep(
                    step_id="s2",
                    step_type=StepType.KNOWLEDGE_LOOKUP,
                    description="Lookup anomaly rules.",
                    query="unusual spending threshold",
                    collections=["banking_policies"],
                    depends_on=["s1"],
                    expected_outcome="Policy thresholds retrieved.",
                ),
                PlanStep(
                    step_id="s3",
                    step_type=StepType.REASONING,
                    description="Identify anomalies.",
                    depends_on=["s1", "s2"],
                    expected_outcome="Findings summarized.",
                ),
            ],
        )

        validator.validate_plan(
            plan,
            domain_allowed_tools=["list_recent_transactions"],
            domain_allowed_collections=["banking_policies"],
            budget=PlanBudget(max_steps=5, max_tool_calls=3),
        )

    def test_rejects_exceeding_max_steps_budget(self) -> None:
        validator = PlanValidator(make_registry())
        plan = ExecutionPlan(
            goal="Too many steps.",
            steps=[
                PlanStep(
                    step_id=f"s{i}",
                    step_type=StepType.REASONING,
                    description=f"Step {i}",
                    expected_outcome="Done",
                )
                for i in range(4)
            ],
        )

        with pytest.raises(PlanValidationError, match="max_steps"):
            validator.validate_plan(
                plan,
                domain_allowed_tools=[],
                domain_allowed_collections=[],
                budget=PlanBudget(max_steps=3),
            )

    def test_rejects_exceeding_tool_call_budget(self) -> None:
        validator = PlanValidator(make_registry())
        plan = ExecutionPlan(
            goal="Too many tools.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Call 1",
                    tool_name="list_recent_transactions",
                    arguments={"limit": 2},
                    expected_outcome="List 1",
                ),
                PlanStep(
                    step_id="s2",
                    step_type=StepType.TOOL_CALL,
                    description="Call 2",
                    tool_name="list_recent_transactions",
                    arguments={"limit": 3},
                    expected_outcome="List 2",
                ),
            ],
        )

        with pytest.raises(PlanValidationError, match="budget"):
            validator.validate_plan(
                plan,
                domain_allowed_tools=["list_recent_transactions"],
                domain_allowed_collections=[],
                budget=PlanBudget(max_steps=5, max_tool_calls=1),
            )

    def test_rejects_dependency_cycle(self) -> None:
        validator = PlanValidator(make_registry())
        plan = ExecutionPlan(
            goal="Cyclic plan.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.REASONING,
                    description="First",
                    depends_on=["s2"],
                    expected_outcome="Done",
                ),
                PlanStep(
                    step_id="s2",
                    step_type=StepType.REASONING,
                    description="Second",
                    depends_on=["s1"],
                    expected_outcome="Done",
                ),
            ],
        )

        with pytest.raises(PlanValidationError, match="cycle"):
            validator.validate_plan(
                plan,
                domain_allowed_tools=[],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

    def test_rejects_invented_or_disallowed_tool(self) -> None:
        validator = PlanValidator(make_registry())

        invented = ExecutionPlan(
            goal="Invent tool.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Use fake tool",
                    tool_name="hack_database",
                    arguments={},
                    expected_outcome="Done",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="not allowed"):
            validator.validate_plan(
                invented,
                domain_allowed_tools=["list_recent_transactions"],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

        unregistered = ExecutionPlan(
            goal="Allowed name but missing in registry.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Ghost tool",
                    tool_name="ghost_tool",
                    arguments={},
                    expected_outcome="Done",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="not registered"):
            validator.validate_plan(
                unregistered,
                domain_allowed_tools=["ghost_tool"],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

    def test_rejects_disabled_tool_and_invalid_arguments(self) -> None:
        validator = PlanValidator(make_registry())

        disabled_plan = ExecutionPlan(
            goal="Disabled tool.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Disabled",
                    tool_name="disabled_tool",
                    arguments={},
                    expected_outcome="Done",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="disabled"):
            validator.validate_plan(
                disabled_plan,
                domain_allowed_tools=["disabled_tool"],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

        bad_args_plan = ExecutionPlan(
            goal="Bad args.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.TOOL_CALL,
                    description="Invalid limit",
                    tool_name="list_recent_transactions",
                    arguments={"limit": "not_an_int"},
                    expected_outcome="Done",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="Invalid arguments"):
            validator.validate_plan(
                bad_args_plan,
                domain_allowed_tools=["list_recent_transactions"],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

    def test_rejects_unauthorized_knowledge_collection_and_tool_smuggling(self) -> None:
        validator = PlanValidator(make_registry())

        bad_rag = ExecutionPlan(
            goal="Read unauthorized collection.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.KNOWLEDGE_LOOKUP,
                    description="Lookup secret",
                    query="secrets",
                    collections=["secret_policies"],
                    expected_outcome="Found",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="unauthorized knowledge collections"):
            validator.validate_plan(
                bad_rag,
                domain_allowed_tools=[],
                domain_allowed_collections=["banking_policies"],
                budget=PlanBudget(),
            )

        smuggled = ExecutionPlan(
            goal="Smuggle tool in reasoning step.",
            steps=[
                PlanStep(
                    step_id="s1",
                    step_type=StepType.REASONING,
                    description="Reasoning",
                    tool_name="list_recent_transactions",
                    expected_outcome="Done",
                )
            ],
        )
        with pytest.raises(PlanValidationError, match="must not specify tool_name"):
            validator.validate_plan(
                smuggled,
                domain_allowed_tools=["list_recent_transactions"],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )

    def test_replan_rejects_reusing_completed_step_id(self) -> None:
        validator = PlanValidator(make_registry())
        with pytest.raises(PlanValidationError, match="already executed"):
            validator.validate_replan(
                [
                    PlanStep(
                        step_id="s1",
                        step_type=StepType.REASONING,
                        description="Reuse ID",
                        expected_outcome="Done",
                    )
                ],
                completed_step_ids={"s1"},
                tool_calls_used=0,
                domain_allowed_tools=[],
                domain_allowed_collections=[],
                budget=PlanBudget(),
            )
