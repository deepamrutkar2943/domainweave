"""ORM models for durable LangGraph checkpoints, channel blobs, and pending writes."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Index, Integer, LargeBinary, String
from sqlalchemy.dialects.mysql import MEDIUMBLOB
from sqlalchemy.orm import Mapped, mapped_column

from domainweave.db.models.base import Base

_BLOB_TYPE = LargeBinary().with_variant(MEDIUMBLOB(), "mysql")


class CheckpointRecord(Base):
    """Durable LangGraph checkpoint row scoped by thread, namespace, and tenant."""

    __tablename__ = "lg_checkpoints"

    thread_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), primary_key=True, default="")
    checkpoint_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parent_checkpoint_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tenant_id: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default="default"
    )
    checkpoint_type: Mapped[str] = mapped_column(String(64), nullable=False)
    checkpoint_payload: Mapped[bytes] = mapped_column(_BLOB_TYPE, nullable=False)
    metadata_type: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_payload: Mapped[bytes] = mapped_column(_BLOB_TYPE, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )

    __table_args__ = (
        Index("ix_lg_checkpoints_thread_ns_id", "thread_id", "checkpoint_ns", "checkpoint_id"),
    )


class CheckpointBlobRecord(Base):
    """Durable LangGraph channel value blob."""

    __tablename__ = "lg_checkpoint_blobs"

    thread_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), primary_key=True, default="")
    channel: Mapped[str] = mapped_column(String(128), primary_key=True)
    version: Mapped[str] = mapped_column(String(128), primary_key=True)
    blob_type: Mapped[str] = mapped_column(String(64), nullable=False)
    blob_payload: Mapped[bytes] = mapped_column(_BLOB_TYPE, nullable=False)


class CheckpointWriteRecord(Base):
    """Durable LangGraph intermediate task writes."""

    __tablename__ = "lg_checkpoint_writes"

    thread_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), primary_key=True, default="")
    checkpoint_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    channel: Mapped[str] = mapped_column(String(128), nullable=False)
    write_type: Mapped[str] = mapped_column(String(64), nullable=False)
    write_payload: Mapped[bytes] = mapped_column(_BLOB_TYPE, nullable=False)
    task_path: Mapped[str] = mapped_column(String(256), nullable=False, default="")
