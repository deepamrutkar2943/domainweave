"""Cross-process rate limiting, worker concurrency caps, and API idempotency."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from domainweave.core.exceptions import (
    ConcurrencyLimitExceededError,
    IdempotencyConflictError,
    RateLimitExceededError,
)
from domainweave.db.models.security import IdempotencyRecord, RateLimitWindowRecord
from domainweave.db.session import DatabaseManager, run_with_retry


class DatabaseRateLimiter:
    """Cross-process fixed-window rate limiter backed by SQLAlchemy (MySQL / SQLite)."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        window_seconds: int = 60,
        principal_limit: int = 60,
        tenant_limit: int = 300,
    ) -> None:
        self._db_manager = db_manager
        self._window_seconds = window_seconds
        self._principal_limit = principal_limit
        self._tenant_limit = tenant_limit

    async def check_and_consume(self, *, tenant_id: str, principal_id: str) -> None:
        """Increment counters for both principal and tenant; raise RateLimitExceededError if over limit."""
        now_epoch = int(time.time())
        window_start = now_epoch // self._window_seconds
        retry_after = max(1, self._window_seconds - (now_epoch % self._window_seconds))
        now_dt = datetime.now(timezone.utc)

        scopes = [
            (f"principal:{tenant_id}:{principal_id}"[:192], self._principal_limit, "principal"),
            (f"tenant:{tenant_id}"[:192], self._tenant_limit, "tenant"),
        ]

        async def _op() -> None:
            async with self._db_manager.session_factory() as session:
                dialect = session.bind.dialect.name if session.bind is not None else "sqlite"
                for scope_key, limit, label in scopes:
                    count = await self._increment_scope(
                        session=session,
                        dialect=dialect,
                        scope_key=scope_key,
                        window_start=window_start,
                        now_dt=now_dt,
                    )
                    if count > limit:
                        await session.rollback()
                        raise RateLimitExceededError(
                            f"Rate limit exceeded for {label}. Retry in {retry_after}s.",
                            retry_after_seconds=retry_after,
                        )
                await session.commit()

        await run_with_retry(
            _op,
            max_attempts=self._db_manager._settings.db_retry_attempts,
            base_delay_seconds=self._db_manager._settings.db_retry_backoff_seconds,
        )

    @staticmethod
    async def _increment_scope(
        *,
        session: Any,
        dialect: str,
        scope_key: str,
        window_start: int,
        now_dt: datetime,
    ) -> int:
        if dialect == "mysql":
            stmt = mysql_insert(RateLimitWindowRecord).values(
                scope_key=scope_key,
                window_start=window_start,
                request_count=1,
                updated_at=now_dt,
            )
            stmt = stmt.on_duplicate_key_update(
                request_count=RateLimitWindowRecord.request_count + 1,
                updated_at=now_dt,
            )
            await session.execute(stmt)
        elif dialect == "sqlite":
            stmt = sqlite_insert(RateLimitWindowRecord).values(
                scope_key=scope_key,
                window_start=window_start,
                request_count=1,
                updated_at=now_dt,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["scope_key", "window_start"],
                set_={
                    "request_count": RateLimitWindowRecord.request_count + 1,
                    "updated_at": now_dt,
                },
            )
            await session.execute(stmt)
        else:
            existing = await session.get(RateLimitWindowRecord, (scope_key, window_start))
            if existing is None:
                session.add(
                    RateLimitWindowRecord(
                        scope_key=scope_key,
                        window_start=window_start,
                        request_count=1,
                        updated_at=now_dt,
                    )
                )
            else:
                existing.request_count += 1
                existing.updated_at = now_dt
            await session.flush()

        row_stmt = select(RateLimitWindowRecord.request_count).where(
            RateLimitWindowRecord.scope_key == scope_key,
            RateLimitWindowRecord.window_start == window_start,
        )
        return int((await session.execute(row_stmt)).scalar_one())


class ConcurrencyLimiter:
    """Enforces non-blocking global and per-tenant active execution limits."""

    def __init__(
        self,
        *,
        max_global: int = 50,
        max_per_tenant: int = 10,
    ) -> None:
        self._max_global = max_global
        self._max_per_tenant = max_per_tenant
        self._global_active = 0
        self._tenant_active: dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def acquire(self, tenant_id: str) -> AsyncIterator[None]:
        async with self._lock:
            if self._global_active >= self._max_global:
                raise ConcurrencyLimitExceededError(
                    "Platform concurrent execution capacity reached. Please retry shortly."
                )
            if self._tenant_active[tenant_id] >= self._max_per_tenant:
                raise ConcurrencyLimitExceededError(
                    f"Concurrent execution limit reached for tenant '{tenant_id}'."
                )
            self._global_active += 1
            self._tenant_active[tenant_id] += 1

        try:
            yield
        finally:
            async with self._lock:
                self._global_active = max(0, self._global_active - 1)
                remaining = max(0, self._tenant_active[tenant_id] - 1)
                if remaining == 0:
                    self._tenant_active.pop(tenant_id, None)
                else:
                    self._tenant_active[tenant_id] = remaining


class IdempotencyStore:
    """Stores and replays idempotent API responses keyed by tenant, principal, and key."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        ttl_seconds: int = 86400,
    ) -> None:
        self._db_manager = db_manager
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def compute_request_hash(*, domain_id: str, message: str, thread_id: str | None) -> str:
        payload = json.dumps(
            {
                "domain_id": domain_id,
                "message": message,
                "thread_id": thread_id or "",
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def get_cached_response(
        self,
        *,
        tenant_id: str,
        principal_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        key = idempotency_key.strip()[:128]
        if not key:
            return None

        async with self._db_manager.session_factory() as session:
            record = await session.get(IdempotencyRecord, (tenant_id, principal_id, key))
            if record is None:
                return None

            expires_at = record.expires_at
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at <= datetime.now(timezone.utc):
                return None

            if record.request_hash != request_hash:
                raise IdempotencyConflictError()

            return dict(record.response_json)

    async def store_response(
        self,
        *,
        tenant_id: str,
        principal_id: str,
        idempotency_key: str,
        request_hash: str,
        response_json: dict[str, Any],
    ) -> None:
        key = idempotency_key.strip()[:128]
        if not key:
            return

        now_dt = datetime.now(timezone.utc)
        expires_dt = now_dt + timedelta(seconds=self._ttl_seconds)

        async def _op() -> None:
            async with self._db_manager.session_factory() as session:
                try:
                    await session.merge(
                        IdempotencyRecord(
                            tenant_id=tenant_id,
                            principal_id=principal_id,
                            idempotency_key=key,
                            request_hash=request_hash,
                            response_json=response_json,
                            created_at=now_dt,
                            expires_at=expires_dt,
                        )
                    )
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

        await run_with_retry(
            _op,
            max_attempts=self._db_manager._settings.db_retry_attempts,
            base_delay_seconds=self._db_manager._settings.db_retry_backoff_seconds,
        )
