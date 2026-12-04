"""Repository for agent run persistence."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from domainweave.db.models.runs import AgentRunRecord


class RunRepository:
    """Encapsulates database access for agent run history."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def record_run(
        self,
        *,
        request_id: str,
        domain_id: str,
        status: str,
        user_message: str,
        response_text: str,
        route_taken: str,
        intent_category: str,
        model_profile_used: str | None = None,
        tool_name: str | None = None,
        tool_execution_status: str | None = None,
    ) -> AgentRunRecord:
        """Insert and commit a new AgentRunRecord."""
        record = AgentRunRecord(
            request_id=request_id,
            domain_id=domain_id,
            status=status,
            user_message=user_message,
            response_text=response_text,
            route_taken=route_taken,
            intent_category=intent_category,
            model_profile_used=model_profile_used,
            tool_name=tool_name,
            tool_execution_status=tool_execution_status,
        )
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_by_request_id(self, request_id: str) -> AgentRunRecord | None:
        """Fetch the run record matching a request ID."""
        stmt = select(AgentRunRecord).where(AgentRunRecord.request_id == request_id)
        result = await self._session.execute(stmt)
        return result.scalars().first()

    async def list_by_domain(self, domain_id: str, limit: int = 50) -> list[AgentRunRecord]:
        """Fetch recent runs for a specific domain."""
        stmt = (
            select(AgentRunRecord)
            .where(AgentRunRecord.domain_id == domain_id)
            .order_by(AgentRunRecord.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
