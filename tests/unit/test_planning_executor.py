"""Unit tests for StepExecutor and OutcomeEvaluator."""

from __future__ import annotations

from unittest.mock import MagicMock

from domainweave.models.gateway import ModelGateway
from domainweave.planning.evaluator import OutcomeEvaluator
from domainweave.planning.executor import StepExecutor
from domainweave.planning.schemas import PlanStep, StepResult, StepStatus, StepType
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition


def build_step_executor(
    test_settings,
    *,
    extra_tool: tuple[ToolDefinition, object] | None = None,
) -> tuple[StepExecutor, ToolRegistry, AuditSink]:
    registry = ToolRegistry()
    register_demo_banking_tools(registry)
    if extra_tool is not None:
        registry.register(extra_tool[0], extra_tool[1])  # type: ignore[arg-type]

    audit_sink = AuditSink()
    tool_executor = ToolExecutor(
        registry=registry,
        policy_engine=PolicyEngine(),
        audit_sink=audit_sink,
    )
    gateway = ModelGateway(settings=test_settings)
    step_executor = StepExecutor(
        model_gateway=gateway,
        tool_registry=registry,
        tool_executor=tool_executor,
    )
    return step_executor, registry, audit_sink


class TestStepExecutorAndEvaluator:
    def test_idempotency_prevents_duplicate_side_effects(self, test_settings) -> None:
        mock_write = MagicMock(return_value={"ok": True})
        write_defn = ToolDefinition(
            name="safe_write_demo",
            description="Write tool without approval for idempotency testing.",
            input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
            output_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
            risk_level=RiskLevel.WRITE,
            requires_approval=False,
        )
        executor, _, _ = build_step_executor(test_settings, extra_tool=(write_defn, mock_write))

        step = PlanStep(
            step_id="s1",
            step_type=StepType.TOOL_CALL,
            description="Perform write once.",
            tool_name="safe_write_demo",
            arguments={"x": 1},
            expected_outcome="Write completed.",
            idempotency_key="idem_key_001",
        )
        seen_keys: set[str] = set()

        first = executor.execute_step(
            step,
            domain_id="banking",
            request_id="req_1",
            permitted_profiles=[],
            enabled_capabilities=["safe_write_demo"],
            knowledge_collections=[],
            prior_results=[],
            executed_idempotency_keys=seen_keys,
        )
        assert first.status == StepStatus.COMPLETED
        assert "idem_key_001" in seen_keys

        # Second invocation with same idempotency_key skips underlying tool
        second = executor.execute_step(
            step,
            domain_id="banking",
            request_id="req_1",
            permitted_profiles=[],
            enabled_capabilities=["safe_write_demo"],
            knowledge_collections=[],
            prior_results=[first],
            executed_idempotency_keys=seen_keys,
        )
        assert second.status == StepStatus.SKIPPED
        assert mock_write.call_count == 1

    def test_approval_required_step_never_invokes_implementation(self, test_settings) -> None:
        mock_flag = MagicMock(
            return_value={"flag_id": "F1", "transaction_id": "T1", "status": "flagged"}
        )
        flag_defn = ToolDefinition(
            name="custom_flag_tool",
            description="Requires approval.",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            risk_level=RiskLevel.WRITE,
            requires_approval=True,
        )
        executor, _, _ = build_step_executor(test_settings, extra_tool=(flag_defn, mock_flag))

        step = PlanStep(
            step_id="s_flag",
            step_type=StepType.TOOL_CALL,
            description="Flag txn.",
            tool_name="custom_flag_tool",
            arguments={},
            expected_outcome="Flag placed.",
        )

        result = executor.execute_step(
            step,
            domain_id="banking",
            request_id="req_2",
            permitted_profiles=[],
            enabled_capabilities=["custom_flag_tool"],
            knowledge_collections=[],
            prior_results=[],
            executed_idempotency_keys=set(),
        )

        assert result.status == StepStatus.PENDING_APPROVAL
        assert result.requires_approval is True
        mock_flag.assert_not_called()

    def test_read_only_tool_retries_transient_error(self, test_settings) -> None:
        calls = {"count": 0}

        def flaky_read(args: dict) -> dict:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("Transient timeout")
            return {"value": 42}

        defn = ToolDefinition(
            name="flaky_read",
            description="Transient read tool.",
            input_schema={"type": "object"},
            output_schema={"type": "object", "properties": {"value": {"type": "integer"}}},
            risk_level=RiskLevel.READ_ONLY,
            requires_approval=False,
        )
        executor, _, _ = build_step_executor(test_settings, extra_tool=(defn, flaky_read))

        step = PlanStep(
            step_id="s_retry",
            step_type=StepType.TOOL_CALL,
            description="Read with retry.",
            tool_name="flaky_read",
            arguments={},
            expected_outcome="Returns 42.",
            max_retries=1,
        )

        result = executor.execute_step(
            step,
            domain_id="banking",
            request_id="req_3",
            permitted_profiles=[],
            enabled_capabilities=["flaky_read"],
            knowledge_collections=[],
            prior_results=[],
            executed_idempotency_keys=set(),
        )

        assert result.status == StepStatus.COMPLETED
        assert result.output == {"value": 42}
        assert result.attempts == 2

    def test_outcome_evaluator_terminal_and_replan_decisions(self) -> None:
        evaluator = OutcomeEvaluator()
        step = PlanStep(
            step_id="s1",
            step_type=StepType.TOOL_CALL,
            description="Step 1",
            tool_name="list_recent_transactions",
            expected_outcome="Transactions returned.",
        )

        approval_eval = evaluator.evaluate(
            goal="Goal",
            step=step,
            step_result=StepResult(
                step_id="s1",
                step_type=StepType.TOOL_CALL,
                status=StepStatus.PENDING_APPROVAL,
                requires_approval=True,
            ),
            has_remaining_steps=True,
        )
        assert approval_eval.should_replan is False
        assert approval_eval.goal_satisfied is False

        failed_eval = evaluator.evaluate(
            goal="Goal",
            step=step,
            step_result=StepResult(
                step_id="s1",
                step_type=StepType.TOOL_CALL,
                status=StepStatus.FAILED,
                error_message="Timeout",
            ),
            has_remaining_steps=True,
        )
        assert failed_eval.should_replan is True

        done_eval = evaluator.evaluate(
            goal="Goal",
            step=step,
            step_result=StepResult(
                step_id="s1",
                step_type=StepType.TOOL_CALL,
                status=StepStatus.COMPLETED,
                output={"count": 4},
            ),
            has_remaining_steps=False,
        )
        assert done_eval.achieved_expected_outcome is True
        assert done_eval.goal_satisfied is True
