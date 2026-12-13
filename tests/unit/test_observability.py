"""Unit tests for Stage 5: structured logging, redaction, metrics, and health probes."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from domainweave.agent.schemas import (
    AgentRunRequest,
    IntentAnalysisResult,
    IntentCategory,
    RunStatus,
    TaskType,
)
from domainweave.core.config import AppSettings, Environment
from domainweave.core.logging import (
    CorrelationAndRedactionFilter,
    JsonLogFormatter,
    redact_sensitive_text,
    reset_correlation_context,
    set_correlation_context,
)
from domainweave.core.metrics import MetricsCollector
from domainweave.domains.schemas import DomainConfig
from domainweave.main import create_app
from domainweave.models.gateway import ModelGateway
from domainweave.models.usage import TokenUsageCallbackHandler
from domainweave.runtime.service import AgentRuntimeService
from domainweave.tools.audit import AuditEvent, AuditEventType, AuditSink
from domainweave.tools.policy import ExecutionPrincipal


class TestObservabilityAndMonitoring:
    def test_redaction_scrubs_secrets_jwts_and_api_keys(self) -> None:
        raw = (
            "Authorization: Bearer super_secret_token_123 "
            "key=nvapi-1234567890abcdef "
            "openai=sk-abcdefghij123456 "
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.signaturepart123 "
            "password=myPassWord! api_key=topsecret99"
        )
        scrubbed = redact_sensitive_text(raw)
        assert "super_secret_token_123" not in scrubbed
        assert "nvapi-1234567890abcdef" not in scrubbed
        assert "sk-abcdefghij123456" not in scrubbed
        assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed
        assert "myPassWord!" not in scrubbed
        assert "topsecret99" not in scrubbed
        assert "[REDACTED]" in scrubbed

    def test_json_formatter_and_correlation_filter_inject_context_and_redact(self) -> None:
        token = set_correlation_context(
            request_id="req-99",
            thread_id="thr-99",
            tenant_id="tenant-obs",
            domain_id="banking",
        )
        try:
            flt = CorrelationAndRedactionFilter()
            fmt = JsonLogFormatter()
            record = logging.LogRecord(
                name="domainweave.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="Connecting with Bearer secret_abc_12345",
                args=(),
                exc_info=None,
            )
            assert flt.filter(record) is True
            parsed = json.loads(fmt.format(record))
            assert parsed["request_id"] == "req-99"
            assert parsed["thread_id"] == "thr-99"
            assert parsed["tenant_id"] == "tenant-obs"
            assert parsed["domain_id"] == "banking"
            assert "secret_abc_12345" not in parsed["message"]
        finally:
            reset_correlation_context(token)

    def test_correlation_header_and_health_readiness_metrics_endpoints(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "obs_ready.db"
        app = create_app(
            AppSettings(
                environment=Environment.TESTING,
                database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
                metrics_enabled=True,
            )
        )
        with TestClient(app) as client:
            live = client.get("/health/live", headers={"X-Request-ID": "corr-123"})
            assert live.status_code == 200
            assert live.json()["status"] == "alive"
            assert live.headers["x-request-id"] == "corr-123"

            ready = client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json()["status"] == "ready"
            assert ready.json()["checks"]["database"] == "connected"

            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            body = metrics_resp.json()
            assert "graph_runs" in body
            assert "model_calls" in body
            assert "database" in body

        # Simulate unhealthy DB readiness failure -> 503
        app.state.db_manager.check_health = AsyncMock(return_value=False)
        client_unhealthy = TestClient(app)
        not_ready = client_unhealthy.get("/health/ready")
        assert not_ready.status_code == 503
        assert not_ready.json()["status"] == "not_ready"

    def test_metrics_collector_tracks_audit_sink_and_llm_latency(self) -> None:
        collector = MetricsCollector()
        sink = AuditSink(metrics=collector)

        sink.record(
            AuditEvent(
                event_type=AuditEventType.POLICY_DECISION,
                request_id="r1",
                domain_id="payments",
                tool_name="request_refund",
                decision="deny",
            )
        )
        sink.record(
            AuditEvent(
                event_type=AuditEventType.TOOL_EXECUTION,
                request_id="r1",
                domain_id="payments",
                tool_name="lookup_payment_status",
                execution_status="success",
            )
        )
        sink.record(
            AuditEvent(
                event_type=AuditEventType.AGENT_RESULT,
                request_id="r1",
                domain_id="payments",
                agent_id="operations_agent",
                execution_status="completed",
                duration_ms=42.5,
            )
        )

        usage_handler = TokenUsageCallbackHandler(metrics=collector)
        rid = uuid4()
        usage_handler.on_llm_start({}, ["prompt"], run_id=rid)
        usage_handler.on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=AIMessage(
                                content="done",
                                usage_metadata={
                                    "input_tokens": 12,
                                    "output_tokens": 8,
                                    "total_tokens": 20,
                                },
                            )
                        )
                    ]
                ]
            ),
            run_id=rid,
        )

        snap = collector.snapshot()
        assert snap["tool_executions"]["by_status"]["deny"] == 1
        assert snap["tool_executions"]["by_status"]["success"] == 1
        assert snap["agent_invocations"]["by_status"]["completed"] == 1
        assert snap["agent_invocations"]["latency_ms"]["max_ms"] == 42.5
        assert snap["model_calls"]["latency_ms"]["count"] == 1
        assert snap["model_calls"]["reported_tokens"]["total"] == 20

    async def test_runtime_records_duration_metrics_and_langsmith_metadata(self) -> None:
        collector = MetricsCollector()
        registry = MagicMock()
        registry.get_domain.return_value = DomainConfig(
            domain_id="general",
            version="1.0",
            display_name="General",
            permitted_model_profiles=["classification", "general_response"],
        )

        gateway = MagicMock(spec=ModelGateway)
        mock_classif = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = IntentAnalysisResult(
            category=IntentCategory.INFORMATIONAL,
            task_type=TaskType.DIRECT_ANSWER,
            rationale="Direct question.",
        )
        mock_classif.with_structured_output.return_value = mock_structured
        mock_gen = MagicMock()
        mock_gen.invoke.return_value = AIMessage(content="Observed answer.")
        gateway.get_chat_model.side_effect = lambda prof, **_kw: (
            mock_classif if prof == "classification" else mock_gen
        )

        svc = AgentRuntimeService(
            domain_registry=registry,
            model_gateway=gateway,
            metrics=collector,
        )
        # Spy on config passed into graph.ainvoke while keeping real execution
        captured_configs: list[dict] = []
        orig_ainvoke = svc.graph.ainvoke

        async def _spy_ainvoke(state, config=None, **kwargs):
            if config:
                captured_configs.append(config)
            return await orig_ainvoke(state, config=config, **kwargs)

        svc.graph = MagicMock()
        svc.graph.ainvoke = AsyncMock(side_effect=_spy_ainvoke)

        principal = ExecutionPrincipal(
            principal_id="u-obs",
            tenant_id="t-obs",
            is_authenticated=True,
        )
        res = await svc.execute_run(
            AgentRunRequest(domain_id="general", message="Hi", thread_id="thr-obs"),
            principal=principal,
        )
        assert res.status == RunStatus.COMPLETED
        assert res.metadata.duration_ms is not None
        assert res.metadata.duration_ms >= 0.0
        assert captured_configs
        assert captured_configs[0]["metadata"]["request_id"] == res.metadata.request_id
        assert captured_configs[0]["metadata"]["thread_id"] == "thr-obs"
        assert captured_configs[0]["metadata"]["tenant_id"] == "t-obs"
        assert "domain:general" in captured_configs[0]["tags"]
        assert collector.snapshot()["graph_runs"]["by_status"]["completed"] == 1
