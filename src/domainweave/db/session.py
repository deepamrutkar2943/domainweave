from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import TypeVar

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from domainweave.core.config import AppSettings
from domainweave.core.metrics import MetricsCollector
from domainweave.db.models.base import Base

logger = logging.getLogger("domainweave.db.session")
_T = TypeVar("_T")
_TRANSIENT_MYSQL_CODES = {1205, 1213, 2006, 2013}


def is_transient_db_error(exc: Exception) -> bool:
    """Return True if a SQLAlchemy exception represents a safe-to-retry transient error."""
    if isinstance(exc, DBAPIError) and exc.connection_invalidated:
        return True
    if isinstance(exc, (OperationalError, DBAPIError)):
        msg = str(exc).lower()
        if "database is locked" in msg or "lost connection" in msg or "deadlock" in msg:
            return True
        orig = getattr(exc, "orig", None)
        args = getattr(orig, "args", ()) if orig is not None else ()
        if args and isinstance(args[0], int) and args[0] in _TRANSIENT_MYSQL_CODES:
            return True
    return False


async def run_with_retry(
    operation: Callable[[], Awaitable[_T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.25,
    metrics: MetricsCollector | None = None,
) -> _T:
    """Execute an async DB operation with bounded exponential backoff on transient failures."""
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            if attempt >= attempts or not is_transient_db_error(exc):
                if metrics is not None:
                    metrics.record_db_error()
                logger.error("Database operation failed (%s).", type(exc).__name__)
                raise
            if metrics is not None:
                metrics.record_db_retry()
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Transient DB error on attempt %d/%d (%s). Retrying in %.2fs.",
                attempt,
                attempts,
                type(exc).__name__,
                delay,
            )
            await asyncio.sleep(delay)
    raise RuntimeError("Unreachable retry loop exit.")


class DatabaseManager:
    """Manages the async database engine and session factory."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._settings = settings
        self._metrics = metrics

        engine_kwargs: dict = {
            "echo": settings.db_echo,
            "pool_pre_ping": True,
        }

        # SQLite in-memory (used in testing) does not support connection pool arguments
        if "sqlite" not in settings.database_url:
            engine_kwargs.update(
                {
                    "pool_size": settings.db_pool_size,
                    "max_overflow": settings.db_max_overflow,
                    "pool_timeout": settings.db_pool_timeout,
                    "pool_recycle": settings.db_pool_recycle,
                }
            )

        self._engine: AsyncEngine = create_async_engine(
            settings.database_url,
            **engine_kwargs,
        )
        self._session_factory = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        logger.info("DatabaseManager initialized.")

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        return self._session_factory

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Dependency for obtaining an AsyncSession."""
        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def create_tables(self) -> None:
        """Create all tables defined in Base metadata."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables verified/created.")

    async def check_health(self) -> bool:
        """Ping database with SELECT 1 to verify connectivity."""
        try:
            async with self._session_factory() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.record_db_error()
            logger.warning("Database health check failed: %s", type(exc).__name__)
            return False

    async def close(self) -> None:
        """Dispose connection pool on application shutdown."""
        await self._engine.dispose()
        logger.info("Database connections closed.")
