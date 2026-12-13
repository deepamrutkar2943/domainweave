"""Durable SQLAlchemy-backed LangGraph checkpointer (MySQL & SQLite async compatible)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from sqlalchemy import delete, select

from domainweave.db.models.checkpoints import (
    CheckpointBlobRecord,
    CheckpointRecord,
    CheckpointWriteRecord,
)
from domainweave.db.session import DatabaseManager, run_with_retry

logger = logging.getLogger("domainweave.db.checkpointer")


class SQLAlchemyCheckpointSaver(BaseCheckpointSaver[str]):
    """Async durable checkpoint store backed by SQLAlchemy (MySQL / SQLite)."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        max_retry_attempts: int = 3,
        retry_backoff_seconds: float = 0.25,
    ) -> None:
        super().__init__()
        self._db_manager = db_manager
        self._max_retry_attempts = max_retry_attempts
        self._retry_backoff_seconds = retry_backoff_seconds

    @staticmethod
    def _extract_tenant_id(config: RunnableConfig, checkpoint: Checkpoint) -> str:
        cfg_tenant = config.get("configurable", {}).get("tenant_id")
        if isinstance(cfg_tenant, str) and cfg_tenant.strip():
            return cfg_tenant.strip()
        channel_values = checkpoint.get("channel_values", {})
        if isinstance(channel_values, dict):
            principal = channel_values.get("principal")
            if isinstance(principal, dict) and principal.get("tenant_id"):
                return str(principal["tenant_id"])
        return "default"

    async def _load_blobs_async(
        self,
        session: Any,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}
        stmt = select(CheckpointBlobRecord).where(
            CheckpointBlobRecord.thread_id == thread_id,
            CheckpointBlobRecord.checkpoint_ns == checkpoint_ns,
            CheckpointBlobRecord.channel.in_(list(versions.keys())),
        )
        rows = (await session.execute(stmt)).scalars().all()
        by_key = {(r.channel, r.version): (r.blob_type, r.blob_payload) for r in rows}

        channel_values: dict[str, Any] = {}
        for channel, version in versions.items():
            found = by_key.get((channel, str(version)))
            if found and found[0] != "empty":
                channel_values[channel] = self.serde.loads_typed(found)
        return channel_values

    async def _load_writes_async(
        self,
        session: Any,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        stmt = (
            select(CheckpointWriteRecord)
            .where(
                CheckpointWriteRecord.thread_id == thread_id,
                CheckpointWriteRecord.checkpoint_ns == checkpoint_ns,
                CheckpointWriteRecord.checkpoint_id == checkpoint_id,
            )
            .order_by(CheckpointWriteRecord.idx.asc())
        )
        rows = (await session.execute(stmt)).scalars().all()
        return [
            (r.task_id, r.channel, self.serde.loads_typed((r.write_type, r.write_payload)))
            for r in rows
        ]

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        expected_tenant = configurable.get("tenant_id")

        async def _op() -> CheckpointTuple | None:
            async with self._db_manager.session_factory() as session:
                stmt = select(CheckpointRecord).where(
                    CheckpointRecord.thread_id == thread_id,
                    CheckpointRecord.checkpoint_ns == checkpoint_ns,
                )
                if checkpoint_id:
                    stmt = stmt.where(CheckpointRecord.checkpoint_id == checkpoint_id)
                else:
                    stmt = stmt.order_by(CheckpointRecord.checkpoint_id.desc()).limit(1)

                row = (await session.execute(stmt)).scalars().first()
                if row is None:
                    return None
                if expected_tenant and row.tenant_id != expected_tenant:
                    return None

                checkpoint_: Checkpoint = self.serde.loads_typed(
                    (row.checkpoint_type, row.checkpoint_payload)
                )
                channel_values = await self._load_blobs_async(
                    session,
                    thread_id,
                    checkpoint_ns,
                    checkpoint_.get("channel_versions", {}),
                )
                pending_writes = await self._load_writes_async(
                    session,
                    thread_id,
                    checkpoint_ns,
                    row.checkpoint_id,
                )
                metadata = self.serde.loads_typed((row.metadata_type, row.metadata_payload))
                return CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": row.checkpoint_id,
                        }
                    },
                    checkpoint={**checkpoint_, "channel_values": channel_values},
                    metadata=metadata,
                    parent_config=(
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": row.parent_checkpoint_id,
                            }
                        }
                        if row.parent_checkpoint_id
                        else None
                    ),
                    pending_writes=pending_writes,
                )

        return await run_with_retry(
            _op,
            max_attempts=self._max_retry_attempts,
            base_delay_seconds=self._retry_backoff_seconds,
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        async with self._db_manager.session_factory() as session:
            stmt = select(CheckpointRecord).order_by(CheckpointRecord.checkpoint_id.desc())
            if config:
                cfg = config["configurable"]
                if "thread_id" in cfg:
                    stmt = stmt.where(CheckpointRecord.thread_id == cfg["thread_id"])
                if "checkpoint_ns" in cfg:
                    stmt = stmt.where(CheckpointRecord.checkpoint_ns == cfg["checkpoint_ns"])
                if cfg.get("tenant_id"):
                    stmt = stmt.where(CheckpointRecord.tenant_id == cfg["tenant_id"])
                if cid := get_checkpoint_id(config):
                    stmt = stmt.where(CheckpointRecord.checkpoint_id == cid)

            if before and (before_cid := get_checkpoint_id(before)):
                stmt = stmt.where(CheckpointRecord.checkpoint_id < before_cid)

            rows = (await session.execute(stmt)).scalars().all()
            yielded = 0
            for row in rows:
                metadata = self.serde.loads_typed((row.metadata_type, row.metadata_payload))
                if filter and not all(
                    query_val == metadata.get(query_key) for query_key, query_val in filter.items()
                ):
                    continue
                if limit is not None and yielded >= limit:
                    break
                yielded += 1

                checkpoint_: Checkpoint = self.serde.loads_typed(
                    (row.checkpoint_type, row.checkpoint_payload)
                )
                channel_values = await self._load_blobs_async(
                    session,
                    row.thread_id,
                    row.checkpoint_ns,
                    checkpoint_.get("channel_versions", {}),
                )
                pending_writes = await self._load_writes_async(
                    session,
                    row.thread_id,
                    row.checkpoint_ns,
                    row.checkpoint_id,
                )
                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": row.thread_id,
                            "checkpoint_ns": row.checkpoint_ns,
                            "checkpoint_id": row.checkpoint_id,
                        }
                    },
                    checkpoint={**checkpoint_, "channel_values": channel_values},
                    metadata=metadata,
                    parent_config=(
                        {
                            "configurable": {
                                "thread_id": row.thread_id,
                                "checkpoint_ns": row.checkpoint_ns,
                                "checkpoint_id": row.parent_checkpoint_id,
                            }
                        }
                        if row.parent_checkpoint_id
                        else None
                    ),
                    pending_writes=pending_writes,
                )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        parent_checkpoint_id = configurable.get("checkpoint_id")
        tenant_id = self._extract_tenant_id(config, checkpoint)

        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]
        ckpt_type, ckpt_payload = self.serde.dumps_typed(c)
        meta_type, meta_payload = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        blob_entries: list[tuple[str, str, str, bytes]] = []
        for k, v in new_versions.items():
            b_type, b_payload = self.serde.dumps_typed(values[k]) if k in values else ("empty", b"")
            blob_entries.append((k, str(v), b_type, b_payload))

        async def _op() -> None:
            async with self._db_manager.session_factory() as session:
                try:
                    for channel, version, b_type, b_payload in blob_entries:
                        await session.merge(
                            CheckpointBlobRecord(
                                thread_id=thread_id,
                                checkpoint_ns=checkpoint_ns,
                                channel=channel,
                                version=version,
                                blob_type=b_type,
                                blob_payload=b_payload,
                            )
                        )
                    await session.merge(
                        CheckpointRecord(
                            thread_id=thread_id,
                            checkpoint_ns=checkpoint_ns,
                            checkpoint_id=checkpoint["id"],
                            parent_checkpoint_id=parent_checkpoint_id,
                            tenant_id=tenant_id,
                            checkpoint_type=ckpt_type,
                            checkpoint_payload=ckpt_payload,
                            metadata_type=meta_type,
                            metadata_payload=meta_payload,
                        )
                    )
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

        await run_with_retry(
            _op,
            max_attempts=self._max_retry_attempts,
            base_delay_seconds=self._retry_backoff_seconds,
        )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        checkpoint_id: str = configurable["checkpoint_id"]

        serialized_writes: list[tuple[int, str, str, bytes]] = []
        for idx, (channel, value) in enumerate(writes):
            write_idx = WRITES_IDX_MAP.get(channel, idx)
            w_type, w_payload = self.serde.dumps_typed(value)
            serialized_writes.append((write_idx, channel, w_type, w_payload))

        async def _op() -> None:
            async with self._db_manager.session_factory() as session:
                try:
                    for write_idx, channel, w_type, w_payload in serialized_writes:
                        if write_idx >= 0:
                            existing = await session.get(
                                CheckpointWriteRecord,
                                (thread_id, checkpoint_ns, checkpoint_id, task_id, write_idx),
                            )
                            if existing is not None:
                                continue
                        await session.merge(
                            CheckpointWriteRecord(
                                thread_id=thread_id,
                                checkpoint_ns=checkpoint_ns,
                                checkpoint_id=checkpoint_id,
                                task_id=task_id,
                                idx=write_idx,
                                channel=channel,
                                write_type=w_type,
                                write_payload=w_payload,
                                task_path=task_path,
                            )
                        )
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

        await run_with_retry(
            _op,
            max_attempts=self._max_retry_attempts,
            base_delay_seconds=self._retry_backoff_seconds,
        )

    async def adelete_thread(self, thread_id: str) -> None:
        async with self._db_manager.session_factory() as session:
            try:
                await session.execute(
                    delete(CheckpointWriteRecord).where(
                        CheckpointWriteRecord.thread_id == thread_id
                    )
                )
                await session.execute(
                    delete(CheckpointBlobRecord).where(CheckpointBlobRecord.thread_id == thread_id)
                )
                await session.execute(
                    delete(CheckpointRecord).where(CheckpointRecord.thread_id == thread_id)
                )
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def cleanup_expired_checkpoints(self, retention_days: int) -> int:
        """Delete checkpoints older than retention_days and clean orphaned blobs/writes."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        async with self._db_manager.session_factory() as session:
            try:
                expired_threads = (
                    (
                        await session.execute(
                            select(CheckpointRecord.thread_id)
                            .where(CheckpointRecord.created_at < cutoff)
                            .distinct()
                        )
                    )
                    .scalars()
                    .all()
                )
                # Keep threads that still have newer checkpoints within retention
                active_threads = set(
                    (
                        await session.execute(
                            select(CheckpointRecord.thread_id)
                            .where(CheckpointRecord.created_at >= cutoff)
                            .distinct()
                        )
                    )
                    .scalars()
                    .all()
                )
                threads_to_purge = [t for t in expired_threads if t not in active_threads]
                result = await session.execute(
                    delete(CheckpointRecord).where(CheckpointRecord.created_at < cutoff)
                )
                if threads_to_purge:
                    await session.execute(
                        delete(CheckpointWriteRecord).where(
                            CheckpointWriteRecord.thread_id.in_(threads_to_purge)
                        )
                    )
                    await session.execute(
                        delete(CheckpointBlobRecord).where(
                            CheckpointBlobRecord.thread_id.in_(threads_to_purge)
                        )
                    )
                await session.commit()
                return int(result.rowcount or 0)
            except Exception:
                await session.rollback()
                raise

    # Synchronous interface is intentionally unsupported because DomainWeave runs async via FastAPI.
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError("Use async checkpointer methods (aget_tuple) via ainvoke.")

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async checkpointer methods (alist).")

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError("Use async checkpointer methods (aput) via ainvoke.")

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError("Use async checkpointer methods (aput_writes) via ainvoke.")
