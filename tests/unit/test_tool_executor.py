"""Unit tests for the Tool Executor."""

from unittest.mock import MagicMock

from domainweave.tools.audit import AuditSink
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import ExecutionPrincipal, PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import (
    RiskLevel,
    ToolDefinition,
    ToolExecutionStatus,
)


def create_executor_and_registry() -> tuple[ToolExecutor, ToolRegistry, AuditSink]:
    registry = ToolRegistry()
    policy_engine = PolicyEngine()
    audit_sink = AuditSink()
    executor = ToolExecutor(
        registry=registry,
        policy_engine=policy_engine,
        audit_sink=audit_sink,
    )
    return executor, registry, audit_sink


class TestToolExecutor:
    def test_execute_authorized_tool_successfully(self) -> None:
        executor, registry, _ = create_executor_and_registry()
        mock_impl = MagicMock(return_value={"status": "confirmed"})

        defn = ToolDefinition(
            name="mock_tool",
            description="A mock tool",
            input_schema={
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
            output_schema={
                "type": "object",
                "properties": {"status": {"type": "string"}},
                "required": ["status"],
            },
            risk_level=RiskLevel.READ_ONLY,
        )
        registry.register(defn, mock_impl)

        result = executor.execute(
            tool_name="mock_tool",
            arguments={"id": "item_123"},
            domain_id="test_domain",
            domain_allowed_tools=["mock_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req_001",
        )

        assert result.status == ToolExecutionStatus.SUCCESS
        assert result.result == {"status": "confirmed"}
        mock_impl.assert_called_once_with({"id": "item_123"})

    def test_execute_rejects_invalid_arguments_schema(self) -> None:
        executor, registry, _ = create_executor_and_registry()
        mock_impl = MagicMock()

        defn = ToolDefinition(
            name="schema_tool",
            description="Schema testing",
            input_schema={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            output_schema={"type": "object"},
            risk_level=RiskLevel.READ_ONLY,
        )
        registry.register(defn, mock_impl)

        result = executor.execute(
            tool_name="schema_tool",
            arguments={"count": "not_an_integer"},
            domain_id="test_domain",
            domain_allowed_tools=["schema_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req_002",
        )

        assert result.status == ToolExecutionStatus.VALIDATION_ERROR
        assert "validation failed" in result.error_message.lower()
        mock_impl.assert_not_called()

    def test_execute_halts_on_require_approval_without_invoking_implementation(self) -> None:
        executor, registry, _ = create_executor_and_registry()
        mock_impl = MagicMock()

        defn = ToolDefinition(
            name="approval_tool",
            description="Requires approval",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            risk_level=RiskLevel.WRITE,
            requires_approval=True,
        )
        registry.register(defn, mock_impl)

        result = executor.execute(
            tool_name="approval_tool",
            arguments={},
            domain_id="test_domain",
            domain_allowed_tools=["approval_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req_003",
        )

        assert result.status == ToolExecutionStatus.PENDING_APPROVAL
        assert result.requires_approval is True
        mock_impl.assert_not_called()

    def test_execute_denied_when_not_allowed_in_domain(self) -> None:
        executor, registry, _ = create_executor_and_registry()
        mock_impl = MagicMock()

        defn = ToolDefinition(
            name="unallowed_tool",
            description="Unallowed tool",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            risk_level=RiskLevel.READ_ONLY,
        )
        registry.register(defn, mock_impl)

        result = executor.execute(
            tool_name="unallowed_tool",
            arguments={},
            domain_id="test_domain",
            domain_allowed_tools=["other_allowed_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req_004",
        )

        assert result.status == ToolExecutionStatus.DENIED
        mock_impl.assert_not_called()

    def test_execute_catches_implementation_failure_safely(self) -> None:
        executor, registry, _ = create_executor_and_registry()

        def crashing_impl(args: dict) -> dict:
            raise RuntimeError("Database connection string exposed: postgres://secret@localhost")

        defn = ToolDefinition(
            name="crashing_tool",
            description="Failing tool",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            risk_level=RiskLevel.READ_ONLY,
        )
        registry.register(defn, crashing_impl)

        result = executor.execute(
            tool_name="crashing_tool",
            arguments={},
            domain_id="test_domain",
            domain_allowed_tools=["crashing_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req_005",
        )

        assert result.status == ToolExecutionStatus.EXECUTION_ERROR
        # Verifies internal secrets/exceptions are not leaked to caller
        assert "postgres" not in (result.error_message or "")
        assert "failed" in (result.error_message or "").lower()
