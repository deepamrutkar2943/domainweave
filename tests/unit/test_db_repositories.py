"""Unit tests for database repositories using in-memory SQLite."""

from datetime import datetime, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from domainweave.db.models.base import Base
from domainweave.db.repositories.audit_repo import AuditRepository
from domainweave.db.repositories.run_repo import RunRepository
from domainweave.tools.audit import AuditEvent, AuditEventType


@pytest.fixture
async def db_session() -> AsyncSession:
    """Creates fresh in-memory database and yields an AsyncSession."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


class TestDatabaseRepositories:
    @pytest.mark.asyncio
    async def test_record_and_get_agent_run(self, db_session: AsyncSession) -> None:
        repo = RunRepository(db_session)
        created = await repo.record_run(
            request_id="req_test_100",
            domain_id="payments",
            status="completed",
            user_message="Check payment PAY-001",
            response_text="Payment completed.",
            route_taken="execute_tool",
            intent_category="action",
            tool_name="lookup_payment_status",
            tool_execution_status="success",
        )
        assert created.id is not None
        assert created.request_id == "req_test_100"

        fetched = await repo.get_by_request_id("req_test_100")
        assert fetched is not None
        assert fetched.domain_id == "payments"
        assert fetched.status == "completed"
        assert fetched.tool_name == "lookup_payment_status"

    @pytest.mark.asyncio
    async def test_list_runs_by_domain(self, db_session: AsyncSession) -> None:
        repo = RunRepository(db_session)
        await repo.record_run(
            request_id="req_1",
            domain_id="general",
            status="completed",
            user_message="Hello",
            response_text="Hi there",
            route_taken="generate_response",
            intent_category="informational",
        )
        await repo.record_run(
            request_id="req_2",
            domain_id="payments",
            status="completed",
            user_message="Status",
            response_text="Done",
            route_taken="generate_response",
            intent_category="informational",
        )

        general_runs = await repo.list_by_domain("general")
        assert len(general_runs) == 1
        assert general_runs[0].request_id == "req_1"

    @pytest.mark.asyncio
    async def test_record_and_list_audit_events(self, db_session: AsyncSession) -> None:
        repo = AuditRepository(db_session)
        event = AuditEvent(
            event_type=AuditEventType.POLICY_DECISION,
            request_id="req_audit_01",
            domain_id="payments",
            tool_name="lookup_payment_status",
            principal_id="anonymous",
            decision="allow",
            timestamp=datetime.now(timezone.utc),
            metadata={"source": "test"},
        )

        record = await repo.record_audit_event(event)
        assert record.id is not None
        assert record.decision == "allow"

        events = await repo.list_by_request_id("req_audit_01")
        assert len(events) == 1
        assert events[0].tool_name == "lookup_payment_status"
        assert events[0].metadata_json == {"source": "test"}
