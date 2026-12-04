"""Database session and connection management."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from domainweave.core.config import AppSettings
from domainweave.db.models.base import Base

logger = logging.getLogger("domainweave.db.session")


class DatabaseManager:
    """Manages the async database engine and session factory."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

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
            logger.warning("Database health check failed: %s", exc)
            return False

    async def close(self) -> None:
        """Dispose connection pool on application shutdown."""
        await self._engine.dispose()
        logger.info("Database connections closed.")
