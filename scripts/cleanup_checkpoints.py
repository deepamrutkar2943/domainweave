"""Prune expired LangGraph checkpoints beyond CHECKPOINT_RETENTION_DAYS."""

from __future__ import annotations

import asyncio

from domainweave.core.config import get_settings
from domainweave.db.checkpointer import SQLAlchemyCheckpointSaver
from domainweave.db.session import DatabaseManager


async def main() -> None:
    settings = get_settings()
    db_manager = DatabaseManager(settings)
    try:
        saver = SQLAlchemyCheckpointSaver(db_manager=db_manager)
        deleted = await saver.cleanup_expired_checkpoints(settings.checkpoint_retention_days)
        print(
            f"Purged {deleted} checkpoint row(s) older than "
            f"{settings.checkpoint_retention_days} day(s)."
        )
    finally:
        await db_manager.close()


if __name__ == "__main__":
    asyncio.run(main())
