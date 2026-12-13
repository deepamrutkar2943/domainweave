"""Unit tests for Stage 3: durable SQLAlchemy checkpointer, thread isolation, and DB retries."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import update
from sqlalchemy.exc import OperationalError

from domainweave.agent.schemas import (
    AgentRunRequest,
    IntentAnalysisResult,
    IntentCategory,
    RunStatus,
    TaskType,
)
from domainweave.core.config import AppSettings, Environment
from domainweave.core.exceptions import AuthorizationError
from domainweave.db.checkpointer import SQLAlchemyCheckpointSaver
from domainweave.db.models.checkpoints import CheckpointRecord
from domainweave.db.repositories.run_repo import RunRepository
from domainweave.db.session import DatabaseManager, run_with_retry
from domainweave.domains.schemas import DomainConfig
from domainweave.models.gateway import ModelGateway
from domainweave.runtime.service import AgentRuntimeService
from domainweave.tools.policy import ExecutionPrincipal


def _sqlite_settings(db_path: Path) -> AppSettings:
    return AppSettings(
        environment=Environment.DEVELOPMENT,
        database_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )


def _mock_gateway(reply: str = "Checkpoint answer.") -> ModelGateway:
    gateway = MagicMock(spec=ModelGateway)

    mock_classif_model = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = IntentAnalysisResult(
        category=IntentCategory.INFORMATIONAL,
        task_type=TaskType.DIRECT_ANSWER,
        rationale="Direct question.",
        is_complex=False,
    )
    mock_classif_model.with_structured_output.return_value = mock_structured

    mock_gen_model = MagicMock()
    mock_gen_model.invoke.return_value = AIMessage(content=reply)

    def _get_chat_model(profile_name: str, **_kwargs):
        if profile_name == "classification":
            return mock_classif_model
        return mock_gen_model

    gateway.get_chat_model.side_effect = _get_chat_model
    return gateway


def _mock_domain_registry() -> MagicMock:
    registry = MagicMock()
    registry.get_domain.return_value = DomainConfig(
        domain_id="general",
        version="1.0",
        display_name="General",
        description="General test domain",
        permitted_model_profiles=["classification", "general_response"],
        allowed_tenants=["*"],
        allow_unauthenticated=True,
    )
    return registry


class TestDurableCheckpointerAndReliability:
    async def test_checkpoint_persists_across_service_restarts_and_separates_ids(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "durable_ckpt.db"
        principal = ExecutionPrincipal(
            principal_id="alice",
            tenant_id="tenant-alpha",
            is_authenticated=True,
        )

        # Process 1: create DB, run workflow with explicit thread_id, and close DB
        db1 = DatabaseManager(_sqlite_settings(db_file))
        await db1.create_tables()
        saver1 = SQLAlchemyCheckpointSaver(db_manager=db1)
        svc1 = AgentRuntimeService(
            domain_registry=_mock_domain_registry(),
            model_gateway=_mock_gateway("First restart turn"),
            db_manager=db1,
            checkpointer=saver1,
        )

        res1 = await svc1.execute_run(
            AgentRunRequest(domain_id="general", message="Hello", thread_id="conv-101"),
            principal=principal,
        )
        assert res1.status == RunStatus.COMPLETED
        assert res1.metadata.thread_id == "conv-101"
        assert res1.metadata.request_id != "conv-101"
        await db1.close()

        # Process 2 ("after restart"): fresh DatabaseManager + SQLAlchemyCheckpointSaver
        db2 = DatabaseManager(_sqlite_settings(db_file))
        saver2 = SQLAlchemyCheckpointSaver(db_manager=db2)
        loaded = await saver2.aget_tuple(
            {"configurable": {"thread_id": "conv-101", "tenant_id": "tenant-alpha"}}
        )
        assert loaded is not None
        assert loaded.checkpoint["channel_values"]["message"] == "Hello"

        # Tenant isolation check at checkpointer level
        cross_tenant_read = await saver2.aget_tuple(
            {"configurable": {"thread_id": "conv-101", "tenant_id": "tenant-beta"}}
        )
        assert cross_tenant_read is None

        # Cross-tenant thread resumption rejected by AgentRuntimeService
        svc2 = AgentRuntimeService(
            domain_registry=_mock_domain_registry(),
            model_gateway=_mock_gateway("Second turn"),
            db_manager=db2,
            checkpointer=saver2,
        )
        other_tenant = ExecutionPrincipal(
            principal_id="mallory",
            tenant_id="tenant-beta",
            is_authenticated=True,
        )
        with pytest.raises(AuthorizationError, match="Cross-tenant thread resumption"):
            await svc2.execute_run(
                AgentRunRequest(domain_id="general", message="Hijack", thread_id="conv-101"),
                principal=other_tenant,
            )

        # Same tenant continues thread_id -> unique request_id, same thread_id
        res2 = await svc2.execute_run(
            AgentRunRequest(domain_id="general", message="Follow-up", thread_id="conv-101"),
            principal=principal,
        )
        assert res2.metadata.thread_id == "conv-101"
        assert res2.metadata.request_id != res1.metadata.request_id

        async for session in db2.get_session():
            latest = await RunRepository(session).get_latest_by_thread_id("conv-101")
            assert latest is not None
            assert latest.tenant_id == "tenant-alpha"
        await db2.close()

    async def test_cleanup_expired_checkpoints_retains_recent_and_purges_old(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "cleanup_ckpt.db"
        db = DatabaseManager(_sqlite_settings(db_file))
        await db.create_tables()
        saver = SQLAlchemyCheckpointSaver(db_manager=db)

        await saver.aput(
            {"configurable": {"thread_id": "old-thread", "checkpoint_ns": "", "tenant_id": "t1"}},
            {
                "v": 1,
                "id": "ckpt-old",
                "ts": "2026-01-01T00:00:00Z",
                "channel_values": {"a": 1},
                "channel_versions": {"a": 1},
                "versions_seen": {},
            },
            {"source": "loop", "step": 1, "parents": {}},
            {"a": 1},
        )
        await saver.aput(
            {"configurable": {"thread_id": "new-thread", "checkpoint_ns": "", "tenant_id": "t1"}},
            {
                "v": 1,
                "id": "ckpt-new",
                "ts": "2026-12-12T00:00:00Z",
                "channel_values": {"a": 2},
                "channel_versions": {"a": 1},
                "versions_seen": {},
            },
            {"source": "loop", "step": 1, "parents": {}},
            {"a": 1},
        )

        # Age only old-thread back 60 days
        old_ts = datetime.now(timezone.utc) - timedelta(days=60)
        async with db.session_factory() as session:
            await session.execute(
                update(CheckpointRecord)
                .where(CheckpointRecord.thread_id == "old-thread")
                .values(created_at=old_ts)
            )
            await session.commit()

        purged = await saver.cleanup_expired_checkpoints(retention_days=30)
        assert purged == 1
        assert await saver.aget_tuple({"configurable": {"thread_id": "old-thread"}}) is None
        assert await saver.aget_tuple({"configurable": {"thread_id": "new-thread"}}) is not None
        await db.close()

    async def test_run_with_retry_retries_transient_db_errors_and_stops_on_fatal(self) -> None:
        attempts = 0

        async def _flaky_op() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise OperationalError("SELECT 1", {}, Exception("database is locked"))
            return "recovered"

        result = await run_with_retry(_flaky_op, max_attempts=3, base_delay_seconds=0.0)
        assert result == "recovered"
        assert attempts == 3

        fatal_attempts = 0

        async def _fatal_op() -> None:
            nonlocal fatal_attempts
            fatal_attempts += 1
            raise ValueError("non-transient bug")

        with pytest.raises(ValueError, match="non-transient bug"):
            await run_with_retry(_fatal_op, max_attempts=3, base_delay_seconds=0.0)
        assert fatal_attempts == 1
