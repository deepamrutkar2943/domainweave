"""ORM model for Agent Run history."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from domainweave.db.models.base import Base, generate_uuid


class AgentRunRecord(Base):
    """Persisted record of a cognitive agent run."""

    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=generate_uuid,
    )
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    domain_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    route_taken: Mapped[str] = mapped_column(String(64), nullable=False)
    intent_category: Mapped[str] = mapped_column(String(64), nullable=False)
    model_profile_used: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tool_execution_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    tenant_id: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default="default"
    )
    principal_id: Mapped[str] = mapped_column(
        String(128), index=True, nullable=False, default="anonymous"
    )
    thread_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
