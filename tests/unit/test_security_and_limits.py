"""Unit tests for Stage 4: API security, rate limits, concurrency, idempotency, and token usage."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from domainweave.agent.schemas import (
    AgentRunMetadata,
    AgentRunRequest,
    AgentRunResult,
    RunStatus,
)
from domainweave.core.config import AppSettings, Environment
from domainweave.core.exceptions import (
    BudgetExceededError,
    ConcurrencyLimitExceededError,
    ExecutionTimeoutError,
    RateLimitExceededError,
)
from domainweave.db.session import DatabaseManager
from domainweave.domains.schemas import DomainConfig
from domainweave.main import create_app
from domainweave.models.gateway import ModelGateway
from domainweave.models.usage import TokenUsageCallbackHandler
from domainweave.runtime.service import AgentRuntimeService
from domainweave.security.limits import ConcurrencyLimiter, DatabaseRateLimiter
from domainweave.tools.policy import ExecutionPrincipal


def _sqlite_settings(db_path: Path, **overrides) -> AppSettings:
    defaults = {
        "environment": Environment.TESTING,
        "database_url": f"sqlite+aiosqlite:///{db_path.as_posix()}",
        "rate_limit_enabled": True,
        "rate_limit_window_seconds": 60,
        "rate_limit_requests_per_minute": 3,
        "rate_limit_tenant_requests_per_minute": 5,
    }
    defaults.update(overrides)
    return AppSettings(**defaults)


class TestApiSecurityAndResourceManagement:
    def test_request_size_limit_rejects_oversized_payload(self) -> None:
        app = create_app(
            AppSettings(
                environment=Environment.TESTING,
                api_max_request_bytes=1024,
            )
        )
        client = TestClient(app)
        oversized_body = {"domain_id": "general", "message": "x" * 2048}
        resp = client.post("/api/v1/agent/run", json=oversized_body)
        assert resp.status_code == 413
        assert resp.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    def test_trusted_host_middleware_blocks_unlisted_host(self) -> None:
        app = create_app(
            AppSettings(
                environment=Environment.TESTING,
                trusted_hosts=["api.domainweave.local"],
            )
        )
        client = TestClient(app, base_url="http://evil.example.com")
        resp = client.get("/health")
        assert resp.status_code == 400

    async def test_cross_process_rate_limiter_enforces_principal_and_tenant_quotas(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "ratelimit.db"
        cfg = _sqlite_settings(
            db_file,
            rate_limit_requests_per_minute=2,
            rate_limit_tenant_requests_per_minute=3,
        )

        db1 = DatabaseManager(cfg)
        await db1.create_tables()
        db2 = DatabaseManager(cfg)

        limiter_worker_1 = DatabaseRateLimiter(
            db1,
            window_seconds=60,
            principal_limit=2,
            tenant_limit=3,
        )
        limiter_worker_2 = DatabaseRateLimiter(
            db2,
            window_seconds=60,
            principal_limit=2,
            tenant_limit=3,
        )

        # Shared across two independent worker DB pools
        await limiter_worker_1.check_and_consume(tenant_id="t1", principal_id="alice")
        await limiter_worker_2.check_and_consume(tenant_id="t1", principal_id="alice")

        # 3rd call from alice exceeds principal limit (2), even on worker 1
        with pytest.raises(RateLimitExceededError):
            await limiter_worker_1.check_and_consume(tenant_id="t1", principal_id="alice")

        # Bob consumes the 3rd tenant slot (limit=3), then Carol hits tenant limit
        await limiter_worker_2.check_and_consume(tenant_id="t1", principal_id="bob")
        with pytest.raises(RateLimitExceededError):
            await limiter_worker_1.check_and_consume(tenant_id="t1", principal_id="carol")

        await db1.close()
        await db2.close()

    def test_api_idempotency_key_replays_and_detects_conflict(self, tmp_path: Path) -> None:
        db_file = tmp_path / "idem_api.db"
        settings = _sqlite_settings(db_file, rate_limit_enabled=False)
        app = create_app(settings)

        call_count = 0

        async def _fake_execute(request: AgentRunRequest, *, principal: ExecutionPrincipal):
            nonlocal call_count
            call_count += 1
            return AgentRunResult(
                status=RunStatus.COMPLETED,
                response=f"Execution #{call_count}",
                metadata=AgentRunMetadata(
                    request_id=f"req-{call_count}",
                    thread_id=f"req-{call_count}",
                    domain_id=request.domain_id,
                    tenant_id=principal.tenant_id,
                    principal_id=principal.principal_id,
                    route_taken="generate_response",
                    intent_category="informational",
                ),
            )

        mock_service = MagicMock(spec=AgentRuntimeService)
        mock_service.execute_run = AsyncMock(side_effect=_fake_execute)
        app.state.agent_service = mock_service

        with TestClient(app) as client:
            r1 = client.post(
                "/api/v1/agent/run",
                headers={"Idempotency-Key": "idem-abc-1"},
                json={"domain_id": "general", "message": "Issue refund"},
            )
            assert r1.status_code == 200
            assert r1.json()["response"] == "Execution #1"

            # Same key + same payload replays without re-invoking service
            r2 = client.post(
                "/api/v1/agent/run",
                headers={"Idempotency-Key": "idem-abc-1"},
                json={"domain_id": "general", "message": "Issue refund"},
            )
            assert r2.status_code == 200
            assert r2.json()["response"] == "Execution #1"
            assert call_count == 1

            # Same key + different payload returns 409 Conflict
            r3 = client.post(
                "/api/v1/agent/run",
                headers={"Idempotency-Key": "idem-abc-1"},
                json={"domain_id": "general", "message": "Different payload"},
            )
            assert r3.status_code == 409

    async def test_concurrency_limiter_caps_and_releases_on_error(self) -> None:
        limiter = ConcurrencyLimiter(max_global=2, max_per_tenant=1)

        async with limiter.acquire("tenant-a"):
            with pytest.raises(ConcurrencyLimitExceededError):
                async with limiter.acquire("tenant-a"):
                    pass
            async with limiter.acquire("tenant-b"):
                with pytest.raises(ConcurrencyLimitExceededError):
                    async with limiter.acquire("tenant-c"):
                        pass

        # Released cleanly even after exceptions
        with pytest.raises(RuntimeError):
            async with limiter.acquire("tenant-a"):
                raise RuntimeError("boom")

        async with limiter.acquire("tenant-a"):
            pass

    async def test_execution_timeout_enforced_by_runtime_service(self) -> None:
        registry = MagicMock()
        registry.get_domain.return_value = DomainConfig(
            domain_id="general",
            version="1.0",
            display_name="General",
            permitted_model_profiles=["classification"],
            policies={"execution_timeout_seconds": 0.05},
        )
        gateway = MagicMock(spec=ModelGateway)
        service = AgentRuntimeService(domain_registry=registry, model_gateway=gateway)

        async def _slow_graph(*_args, **_kwargs):
            await asyncio.sleep(0.5)
            return {}

        service.graph = MagicMock()
        service.graph.ainvoke = AsyncMock(side_effect=_slow_graph)

        with pytest.raises(ExecutionTimeoutError, match="timed out"):
            await service.execute_run(AgentRunRequest(domain_id="general", message="Slow task"))

    def test_token_usage_callback_reports_honestly_and_enforces_budget(self) -> None:
        # 1. Provider omits usage metadata -> stays "unavailable" with None counts
        unreported = TokenUsageCallbackHandler(max_tokens_per_run=100)
        unreported.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage(content="hi"))]]),
            run_id=uuid4(),
        )
        assert unreported.summary().status == "unavailable"
        assert unreported.summary().total_tokens is None

        # 2. Mixed calls (1 reported, 1 unreported) -> "partial"
        mixed = TokenUsageCallbackHandler()
        mixed.on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=AIMessage(
                                content="ok",
                                usage_metadata={
                                    "input_tokens": 10,
                                    "output_tokens": 5,
                                    "total_tokens": 15,
                                },
                            )
                        )
                    ]
                ]
            ),
            run_id=uuid4(),
        )
        mixed.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage(content="no usage"))]]),
            run_id=uuid4(),
        )
        summary = mixed.summary()
        assert summary.status == "partial"
        assert summary.total_tokens == 15

        # 3. Exceeding max_tokens_per_run raises BudgetExceededError
        capped = TokenUsageCallbackHandler(max_tokens_per_run=20)
        with pytest.raises(BudgetExceededError, match="exceeded"):
            capped.on_llm_end(
                LLMResult(
                    generations=[
                        [
                            ChatGeneration(
                                message=AIMessage(
                                    content="big",
                                    usage_metadata={
                                        "input_tokens": 15,
                                        "output_tokens": 10,
                                        "total_tokens": 25,
                                    },
                                )
                            )
                        ]
                    ]
                ),
                run_id=uuid4(),
            )
