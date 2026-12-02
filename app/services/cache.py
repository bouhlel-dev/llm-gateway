from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from redis.asyncio import Redis

from app.api.schemas import ChatCompletionRequest, Usage
from app.db.models import SemanticCacheEntryModel
from app.providers.base import ProviderResponse


@dataclass(frozen=True)
class CachedResponse:
    content: str
    model: str
    provider: str
    usage: Usage
    cache_type: str


class Embedder(Protocol):
    async def embed(self, text: str) -> list[float]: ...

    async def warm(self) -> None: ...


class SemanticRepository(Protocol):
    async def find_semantic_cache(
        self, *, scope: str, model: str, embedding: list[float], threshold: float
    ) -> tuple[SemanticCacheEntryModel, float] | None: ...

    async def put_semantic_cache(self, entry: SemanticCacheEntryModel) -> None: ...


class MultilingualE5Embedder:
    """Lazy loader so a gateway can still serve traffic if embedding dependencies are absent."""

    def __init__(self, model_name: str, dimensions: int, timeout_seconds: float) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self.timeout_seconds = timeout_seconds
        self._model: Any | None = None
        self._lock = asyncio.Lock()
        self._load_lock = threading.Lock()

    def _load(self) -> None:
        if self._model is None:
            # A deadline can strand the thread that started loading, so only one loader may run at a
            # time or two of them would each put a 470 MB model in memory.
            with self._load_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:
                        raise RuntimeError("Semantic cache dependencies are not installed.") from exc
                    self._model = SentenceTransformer(self.model_name)

    def _load_and_encode(self, text: str) -> list[float]:
        self._load()
        vector = self._model.encode(f"query: {text}", normalize_embeddings=True)
        result = vector.tolist()
        if len(result) != self.dimensions:
            raise RuntimeError(f"Embedding dimension mismatch: expected {self.dimensions}, got {len(result)}.")
        return result

    async def embed(self, text: str) -> list[float]:
        # The deadline covers waiting for the lock as well, so a request cannot queue behind a stalled load.
        return await asyncio.wait_for(self._encode(text), self.timeout_seconds)

    async def _encode(self, text: str) -> list[float]:
        async with self._lock:
            return await asyncio.to_thread(self._load_and_encode, text)

    async def warm(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._load)


def cacheable_fingerprint(request: ChatCompletionRequest) -> str:
    payload = {
        "model": request.model,
        "messages": [message.model_dump(exclude_none=True) for message in request.messages],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "top_p": request.top_p,
        "stop": request.stop,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def semantic_text(request: ChatCompletionRequest) -> str:
    return "\n".join(f"{message.role}: {message.content or ''}" for message in request.messages)


def semantic_variant(request: ChatCompletionRequest) -> str:
    """Keep semantic reuse within behaviorally equivalent generation settings."""
    payload = {
        "model": request.model,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "top_p": request.top_p,
        "stop": request.stop,
        "system": [message.content for message in request.messages if message.role == "system"],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"{request.model}:{digest}"


class CacheService:
    def __init__(
        self,
        *,
        redis: Redis,
        repository: SemanticRepository,
        embedder: Embedder | None,
        exact_ttl_seconds: int,
        semantic_ttl_seconds: int,
        semantic_threshold: float,
        semantic_enabled: bool,
    ) -> None:
        self.redis = redis
        self.repository = repository
        self.embedder = embedder
        self.exact_ttl_seconds = exact_ttl_seconds
        self.semantic_ttl_seconds = semantic_ttl_seconds
        self.semantic_threshold = semantic_threshold
        self.semantic_enabled = semantic_enabled
        # asyncio keeps only weak references to running tasks, so the service has to hold them itself.
        self._pending: set[asyncio.Task[None]] = set()

    @staticmethod
    def _redis_key(scope: str, fingerprint: str) -> str:
        return f"gateway:exact-cache:{scope}:{fingerprint}"

    @staticmethod
    def _serialize(response: CachedResponse) -> str:
        return json.dumps(
            {
                "content": response.content,
                "model": response.model,
                "provider": response.provider,
                "usage": response.usage.model_dump(),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _deserialize(payload: str, cache_type: str) -> CachedResponse:
        item = json.loads(payload)
        return CachedResponse(
            content=item["content"],
            model=item["model"],
            provider=item["provider"],
            usage=Usage.model_validate(item["usage"]),
            cache_type=cache_type,
        )

    async def get(self, scope: str, request: ChatCompletionRequest) -> CachedResponse | None:
        fingerprint = cacheable_fingerprint(request)
        try:
            payload = await self.redis.get(self._redis_key(scope, fingerprint))
        except Exception:
            payload = None
        if payload:
            try:
                return self._deserialize(payload, "exact")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                return None
        if not self.semantic_enabled or not self.embedder:
            return None
        try:
            embedding = await self.embedder.embed(semantic_text(request))
            match = await self.repository.find_semantic_cache(
                scope=scope,
                model=semantic_variant(request),
                embedding=embedding,
                threshold=self.semantic_threshold,
            )
        except Exception:
            return None
        if not match:
            return None
        entry, _similarity = match
        hit = CachedResponse(
            content=entry.content,
            model=entry.response_model,
            provider=entry.provider,
            usage=Usage(
                prompt_tokens=entry.prompt_tokens,
                completion_tokens=entry.completion_tokens,
                total_tokens=entry.prompt_tokens + entry.completion_tokens,
            ),
            cache_type="semantic",
        )
        try:
            await self.redis.set(
                self._redis_key(scope, fingerprint), self._serialize(hit), ex=self.exact_ttl_seconds
            )
        except Exception:
            pass
        return hit

    async def put(
        self, scope: str, request: ChatCompletionRequest, response: ProviderResponse, provider: str
    ) -> None:
        fingerprint = cacheable_fingerprint(request)
        cached = CachedResponse(response.content, response.model, provider, response.usage, "exact")
        try:
            await self.redis.set(
                self._redis_key(scope, fingerprint), self._serialize(cached), ex=self.exact_ttl_seconds
            )
        except Exception:
            pass
        if not self.semantic_enabled or not self.embedder:
            return
        self._spawn(self._store_semantic(scope, request, response, provider, fingerprint))

    def _spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _store_semantic(
        self,
        scope: str,
        request: ChatCompletionRequest,
        response: ProviderResponse,
        provider: str,
        fingerprint: str,
    ) -> None:
        try:
            embedding = await self.embedder.embed(semantic_text(request))
            await self.repository.put_semantic_cache(
                SemanticCacheEntryModel(
                    scope=scope,
                    model=semantic_variant(request),
                    request_fingerprint=fingerprint,
                    embedding=embedding,
                    content=response.content,
                    response_model=response.model,
                    provider=provider,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    expires_at=datetime.now(UTC) + timedelta(seconds=self.semantic_ttl_seconds),
                )
            )
        except Exception:
            # The client already has its answer; a stalled embedding must not travel back to it.
            return

    async def warm(self) -> None:
        if not self.semantic_enabled or not self.embedder:
            return
        try:
            await self.embedder.warm()
        except Exception:
            # Serving continues without the embedding model; semantic lookups simply miss.
            return

    async def drain(self) -> None:
        """Let in-flight semantic writes finish before the database connection goes away."""
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)
