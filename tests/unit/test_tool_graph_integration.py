"""Unit tests for LangGraph tool execution integration."""

from unittest.mock import MagicMock

from domainweave.agent.graph import build_cognitive_graph
from domainweave.agent.schemas import (
    CognitiveGraphState,
    IntentAnalysisResult,
    IntentCategory,
    RunStatus,
    TaskType,
)
from domainweave.models.gateway import ModelGateway
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.payment_tools import register_demo_payment_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import ToolInvocationRequest


def create_tool_infrastructure() -> tuple[ToolRegistry, ToolExecutor, AuditSink]:
    registry = ToolRegistry()
    register_demo_payment_tools(registry)
    policy_engine = PolicyEngine()
    audit_sink = AuditSink()
    executor = ToolExecutor(
        registry=registry,
        policy_engine=policy_engine,
        audit_sink=audit_sink,
    )
    return registry, executor, audit_sink


class TestToolGraphIntegration:
    def test_tool_route_authorized_lookup(self, test_settings) -> None:
        registry, executor, _ = create_tool_infrastructure()
        gateway = ModelGateway(settings=test_settings)

        # 1. Mock intent analyzer and tool proposal
        mock_classif_model = MagicMock()
        mock_classif_model.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.ACTION_REQUEST,
                rationale="User wants to look up payment",
                required_capabilities=["lookup_payment_status"],
            ),
            ToolInvocationRequest(
                tool_name="lookup_payment_status",
                arguments={"payment_id": "PAY-001"},
            ),
        ]

        # 2. Mock general response LLM
        mock_resp_model = MagicMock()
        mock_resp_model.invoke.return_value.content = "Payment PAY-001 is completed for $150.00."

        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif_model if name == "classification" else mock_resp_model
            )
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=executor,
        )

        initial_state: CognitiveGraphState = {
            "domain_id": "payments",
            "message": "What is the status of PAY-001?",
            "permitted_profiles": ["classification", "general_response"],
            "enabled_capabilities": ["lookup_payment_status"],
            "request_id": "test_req_001",
        }

        final_state = graph.invoke(initial_state)

        assert final_state.get("status") == RunStatus.COMPLETED.value
        assert final_state.get("tool_name") == "lookup_payment_status"
        assert final_state.get("tool_result", {}).get("status") == "completed"
        assert final_state.get("tool_execution_status") == "success"

    def test_tool_route_pending_approval_for_refund(self, test_settings) -> None:
        registry, executor, _ = create_tool_infrastructure()
        gateway = ModelGateway(settings=test_settings)

        mock_classif_model = MagicMock()
        mock_classif_model.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.ACTION_REQUEST,
                rationale="User wants refund",
                required_capabilities=["request_refund"],
            ),
            ToolInvocationRequest(
                tool_name="request_refund",
                arguments={"payment_id": "PAY-001", "reason": "Defective item"},
            ),
        ]

        gateway.get_chat_model = MagicMock(return_value=mock_classif_model)

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=executor,
        )

        initial_state: CognitiveGraphState = {
            "domain_id": "payments",
            "message": "Please refund PAY-001",
            "permitted_profiles": ["classification"],
            "enabled_capabilities": ["request_refund"],
            "request_id": "test_req_002",
        }

        final_state = graph.invoke(initial_state)

        assert final_state.get("status") == RunStatus.PENDING_APPROVAL.value
        assert "explicit approval" in final_state.get("response", "").lower()

    def test_tool_route_denied_when_domain_disallows_capability(self, test_settings) -> None:
        registry, executor, _ = create_tool_infrastructure()
        gateway = ModelGateway(settings=test_settings)

        mock_classif_model = MagicMock()
        mock_classif_model.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.ACTION_REQUEST,
                rationale="User wants refund",
                required_capabilities=["request_refund"],
            ),
            ToolInvocationRequest(
                tool_name="request_refund",
                arguments={"payment_id": "PAY-001", "reason": "Defective item"},
            ),
        ]

        gateway.get_chat_model = MagicMock(return_value=mock_classif_model)

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=executor,
        )

        # General domain only allows lookup_payment_status, NOT request_refund
        initial_state: CognitiveGraphState = {
            "domain_id": "general",
            "message": "Please refund PAY-001",
            "permitted_profiles": ["classification"],
            "enabled_capabilities": ["lookup_payment_status"],
            "request_id": "test_req_003",
        }

        final_state = graph.invoke(initial_state)

        # Router routes to unsupported_action because request_refund is not enabled in domain
        assert final_state.get("status") == RunStatus.UNSUPPORTED.value
