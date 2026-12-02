from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select, update

from app.db.models import APIKeyModel, SemanticCacheEntryModel, UsageRecordModel
from app.db.session import Database


class GatewayRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    async def get_api_key(self, key_id: str) -> APIKeyModel | None:
        async with self.database.sessions() as session:
            return await session.scalar(select(APIKeyModel).where(APIKeyModel.key_id == key_id))

    async def create_api_key(self, item: APIKeyModel) -> APIKeyModel:
        async with self.database.sessions() as session:
            session.add(item)
            await session.commit()
            await session.refresh(item)
            return item

    async def touch_api_key(self, key_id: uuid.UUID) -> None:
        async with self.database.sessions() as session:
            await session.execute(
                update(APIKeyModel).where(APIKeyModel.id == key_id).values(last_used_at=datetime.now(UTC))
            )
            await session.commit()

    async def monthly_usage(self, key_id: uuid.UUID, now: datetime | None = None) -> tuple[int, Decimal]:
        current = now or datetime.now(UTC)
        start = current.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        async with self.database.sessions() as session:
            row = (await session.execute(
                select(
                    func.coalesce(func.sum(UsageRecordModel.total_tokens), 0),
                    func.coalesce(func.sum(UsageRecordModel.cost_usd), Decimal("0")),
                ).where(UsageRecordModel.api_key_id == key_id, UsageRecordModel.created_at >= start)
            )).one()
            return int(row[0]), Decimal(row[1])

    async def record_usage(
        self,
        *,
        key_id: uuid.UUID,
        provider: str,
        model: str,
        language: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: Decimal,
    ) -> None:
        async with self.database.sessions() as session:
            session.add(
                UsageRecordModel(
                    api_key_id=key_id,
                    provider=provider,
                    model=model,
                    language=language,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    cost_usd=cost_usd,
                )
            )
            await session.commit()

    async def find_semantic_cache(
        self, *, scope: str, model: str, embedding: list[float], threshold: float
    ) -> tuple[SemanticCacheEntryModel, float] | None:
        distance = SemanticCacheEntryModel.embedding.cosine_distance(embedding).label("distance")
        now = datetime.now(UTC)
        async with self.database.sessions() as session:
            row = (
                await session.execute(
                    select(SemanticCacheEntryModel, distance)
                    .where(
                        SemanticCacheEntryModel.scope == scope,
                        SemanticCacheEntryModel.model == model,
                        SemanticCacheEntryModel.expires_at > now,
                    )
                    .order_by(distance)
                    .limit(1)
                )
            ).first()
        if not row:
            return None
        entry, cosine_distance = row
        similarity = 1 - float(cosine_distance)
        return (entry, similarity) if similarity >= threshold else None

    async def put_semantic_cache(self, entry: SemanticCacheEntryModel) -> None:
        async with self.database.sessions() as session:
            existing = await session.scalar(
                select(SemanticCacheEntryModel).where(
                    SemanticCacheEntryModel.scope == entry.scope,
                    SemanticCacheEntryModel.request_fingerprint == entry.request_fingerprint,
                )
            )
            if existing:
                existing.embedding = entry.embedding
                existing.content = entry.content
                existing.response_model = entry.response_model
                existing.provider = entry.provider
                existing.prompt_tokens = entry.prompt_tokens
                existing.completion_tokens = entry.completion_tokens
                existing.expires_at = entry.expires_at
            else:
                session.add(entry)
            await session.commit()
