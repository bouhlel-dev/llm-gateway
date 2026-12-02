from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import pytest

from app.api.schemas import ChatCompletionRequest, ChatMessage, Usage
from app.providers.base import ProviderResponse
from app.services.cache import CacheService, MultilingualE5Embedder


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.data[key] = value


@dataclass
class CacheEntry:
    content: str
    response_model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int


class FakeRepository:
    def __init__(self) -> None:
        self.entries: list[object] = []
        self.match: tuple[object, float] | None = None

    async def find_semantic_cache(self, **kwargs: object):
        return self.match

    async def put_semantic_cache(self, entry: object) -> None:
        self.entries.append(entry)


class BilingualEmbedder:
    async def embed(self, text: str) -> list[float]:
        if "capital" in text or "capitale" in text:
            return [1.0, 0.0]
        return [0.0, 1.0]

    async def warm(self) -> None:
        return None


class BlockedEmbedder(BilingualEmbedder):
    """Stands in for a model that is still loading or downloading."""

    def __init__(self) -> None:
        self.released = asyncio.Event()

    async def embed(self, text: str) -> list[float]:
        await self.released.wait()
        return [1.0, 0.0]


def request(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="gateway-auto", messages=[ChatMessage(role="user", content=text)])


def cache(redis: FakeRedis, repository: FakeRepository) -> CacheService:
    return CacheService(
        redis=redis,
        repository=repository,
        embedder=BilingualEmbedder(),
        exact_ttl_seconds=60,
        semantic_ttl_seconds=60,
        semantic_threshold=0.91,
        semantic_enabled=True,
    )


async def test_exact_cache_returns_a_provider_response_without_embedding():
    redis, repository = FakeRedis(), FakeRepository()
    service = cache(redis, repository)
    source = ProviderResponse("東京", "gemini", Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3))
    await service.put("gwk_a", request("日本の首都は？"), source, "gemini")
    hit = await service.get("gwk_a", request("日本の首都は？"))
    assert hit is not None
    assert hit.cache_type == "exact"
    assert hit.content == "東京"


async def test_french_paraphrase_hits_multilingual_semantic_cache():
    redis, repository = FakeRedis(), FakeRepository()
    repository.match = (
        CacheEntry("Paris est la capitale de la France.", "gemini", "gemini", 5, 4),
        0.96,
    )
    service = cache(redis, repository)
    hit = await service.get("gwk_a", request("Quelle est la capitale de la France ?"))
    assert hit is not None
    assert hit.cache_type == "semantic"
    assert hit.content.startswith("Paris")
    promoted = await service.get("gwk_a", request("Quelle est la capitale de la France ?"))
    assert promoted is not None
    assert promoted.cache_type == "exact"


async def test_semantic_cache_isolated_per_key_scope():
    redis, repository = FakeRedis(), FakeRepository()
    repository.match = None
    service = cache(redis, repository)
    source = ProviderResponse("Paris", "gemini", Usage(total_tokens=3))
    await service.put("gwk_a", request("What is the capital of France?"), source, "gemini")
    await service.drain()
    assert await service.get("gwk_b", request("What is the capital of France?")) is None


async def test_semantic_write_does_not_hold_up_the_response():
    redis, repository = FakeRedis(), FakeRepository()
    embedder = BlockedEmbedder()
    service = CacheService(
        redis=redis,
        repository=repository,
        embedder=embedder,
        exact_ttl_seconds=60,
        semantic_ttl_seconds=60,
        semantic_threshold=0.91,
        semantic_enabled=True,
    )
    source = ProviderResponse("Paris", "gemini", Usage(total_tokens=3))

    await service.put("gwk_a", request("What is the capital of France?"), source, "gemini")

    assert redis.data
    assert repository.entries == []

    embedder.released.set()
    await service.drain()

    assert len(repository.entries) == 1


async def test_embedder_gives_up_rather_than_hanging_on_a_stalled_load():
    class StalledEmbedder(MultilingualE5Embedder):
        def _load_and_encode(self, text: str) -> list[float]:
            time.sleep(0.5)
            return [0.0] * self.dimensions

    embedder = StalledEmbedder("intfloat/multilingual-e5-small", 3, timeout_seconds=0.05)

    with pytest.raises(TimeoutError):
        await embedder.embed("What is the capital of France?")


async def test_a_stalled_warm_does_not_hold_up_a_semantic_lookup():
    class StalledEmbedder(MultilingualE5Embedder):
        def _load(self) -> None:
            time.sleep(0.5)

    embedder = StalledEmbedder("intfloat/multilingual-e5-small", 3, timeout_seconds=0.05)
    warming = asyncio.create_task(embedder.warm())
    await asyncio.sleep(0)

    with pytest.raises(TimeoutError):
        await embedder.embed("What is the capital of France?")

    warming.cancel()
    await asyncio.gather(warming, return_exceptions=True)
