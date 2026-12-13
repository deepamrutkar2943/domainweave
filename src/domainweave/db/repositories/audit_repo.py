"""Repository for audit event persistence."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from domainweave.db.models.audit import AuditEventRecord
from domainweave.tools.audit import AuditEvent


class AuditRepository:
    """Encapsulates database access for audit logs."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def record_audit_event(self, event: AuditEvent) -> AuditEventRecord:
        """Persist an AuditEvent instance into the audit_events table."""
        record = AuditEventRecord(
            request_id=event.request_id,
            domain_id=event.domain_id,
            tenant_id=event.tenant_id,
            event_type=event.event_type.value,
            tool_name=event.tool_name,
            principal_id=event.principal_id,
            decision=event.decision,
            execution_status=event.execution_status,
            requires_approval=event.requires_approval,
            metadata_json=event.metadata,
            timestamp=event.timestamp,
        )
        self._session.add(record)
        await self._session.flush()
        return record

    async def list_by_request_id(
        self,
        request_id: str,
        *,
        tenant_id: str | None = None,
    ) -> list[AuditEventRecord]:
        """Fetch all audit events associated with a request ID."""
        stmt = select(AuditEventRecord).where(AuditEventRecord.request_id == request_id)
        if tenant_id is not None:
            stmt = stmt.where(AuditEventRecord.tenant_id == tenant_id)
        stmt = stmt.order_by(AuditEventRecord.timestamp.asc())
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
