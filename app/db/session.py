from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.db.models import Base


class Database:
    def __init__(self, url: str) -> None:
        self.engine: AsyncEngine = create_async_engine(url, pool_pre_ping=True)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def initialize(self) -> None:
        """Bootstrap local installations. Production deployments should run migrations first."""
        async with self.engine.begin() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await connection.run_sync(Base.metadata.create_all)
            await connection.execute(
                text(
                    "ALTER TABLE usage_records "
                    "ADD COLUMN IF NOT EXISTS language VARCHAR(8) NOT NULL DEFAULT 'unknown'"
                )
            )
            await connection.execute(
                text("CREATE INDEX IF NOT EXISTS ix_usage_records_language ON usage_records (language)")
            )
            # Early bootstraps made request_fingerprint unique across all keys, so one key's entry blocked
            # every other key from storing the same question. create_all never revisits an existing table.
            await connection.execute(
                text(
                    """
                    DO $$
                    BEGIN
                      IF EXISTS (
                        SELECT 1
                        FROM pg_index i
                        JOIN pg_class idx ON idx.oid = i.indexrelid
                        JOIN pg_class tbl ON tbl.oid = i.indrelid
                        WHERE tbl.relname = 'semantic_cache_entries'
                          AND idx.relname = 'ix_semantic_cache_entries_request_fingerprint'
                          AND i.indisunique
                      ) THEN
                        DROP INDEX ix_semantic_cache_entries_request_fingerprint;
                      END IF;
                    END $$;
                    """
                )
            )
            await connection.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_semantic_cache_scope_fingerprint "
                    "ON semantic_cache_entries (scope, request_fingerprint)"
                )
            )

    async def close(self) -> None:
        await self.engine.dispose()
