from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ErrorBody,
    ErrorResponse,
    Usage,
)
from app.core.errors import GatewayError
from app.dependencies import require_api_key
from app.observability.metrics import CACHE_LOOKUPS, COST_USD, TOKENS
from app.observability.tracing import tracer
from app.providers.base import ProviderResponse
from app.services.auth import AuthenticatedKey, AuthService
from app.services.cache import CachedResponse, CacheService
from app.services.language import request_language
from app.services.routing import ProviderRouter

router = APIRouter(prefix="/v1")


def _router(request: Request) -> ProviderRouter:
    return request.app.state.router


def _cache(request: Request) -> CacheService:
    return request.app.state.cache


def _sse(data: dict[str, object] | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n"


async def _record_completion(
    auth: AuthService,
    key: AuthenticatedKey,
    provider: str,
    model: str,
    usage: Usage,
    language: str,
    *,
    cached: bool,
) -> None:
    cost = await auth.record_usage(key, provider, model, usage, cached=cached, language=language)
    cache_label = "hit" if cached else "miss"
    TOKENS.labels("prompt", provider, language, cache_label).inc(usage.prompt_tokens)
    TOKENS.labels("completion", provider, language, cache_label).inc(usage.completion_tokens)
    if cost:
        COST_USD.labels(provider, language).inc(float(cost))


async def _stream_response(
    request: ChatCompletionRequest,
    service: ProviderRouter,
    auth: AuthService,
    key: AuthenticatedKey,
    cache: CacheService,
    language: str,
) -> AsyncIterator[str]:
    stream_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    first = True
    provider_name = "unknown"
    usage = Usage()
    parts: list[str] = []
    failed = False
    try:
        async for chunk, provider_name in service.stream(request):
            if chunk.usage:
                usage = chunk.usage
            delta: dict[str, str] = {}
            if first:
                delta["role"] = "assistant"
                first = False
            if chunk.content:
                delta["content"] = chunk.content
                parts.append(chunk.content)
            if delta or chunk.finish_reason:
                yield _sse({"id": stream_id, "object": "chat.completion.chunk", "created": created,
                            "model": request.model, "system_fingerprint": f"gateway-{provider_name}",
                            "choices": [{"index": 0, "delta": delta, "finish_reason": chunk.finish_reason}]})
    except GatewayError as exc:
        # Status headers are already sent, so the failure has to travel inside the stream.
        failed = True
        yield _sse({"error": {"message": exc.message, "type": "gateway_error", "code": exc.code}})
    if not failed:
        result = ProviderResponse("".join(parts), request.model, usage)
        await cache.put(key.key_id, request, result, provider_name)
        await _record_completion(auth, key, provider_name, request.model, usage, language, cached=False)
    yield _sse("[DONE]")


async def _cached_stream_response(
    request: ChatCompletionRequest,
    auth: AuthService,
    key: AuthenticatedKey,
    hit: CachedResponse,
    language: str,
) -> AsyncIterator[str]:
    stream_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    yield _sse(
        {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": hit.model,
            "system_fingerprint": f"gateway-cache-{hit.cache_type}",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": hit.content}, "finish_reason": "stop"}],
        }
    )
    await _record_completion(auth, key, hit.provider, hit.model, hit.usage, language, cached=True)
    yield _sse("[DONE]")


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    key: Annotated[AuthenticatedKey, Depends(require_api_key)],
):
    service = _router(request)
    cache = _cache(request)
    language = request_language(payload)
    request.state.language = language
    with tracer(__name__).start_as_current_span("gateway.chat_completion") as span:
        span.set_attribute("llm.request.language", language)
        span.set_attribute("llm.request.model", payload.model)
        hit = await cache.get(key.key_id, payload)
        cache_result = hit.cache_type if hit else "miss"
        request.state.cache = cache_result
        CACHE_LOOKUPS.labels(cache_result, language).inc()
        span.set_attribute("gateway.cache.result", cache_result)
    if payload.stream:
        if hit:
            return StreamingResponse(
                _cached_stream_response(payload, request.app.state.auth, key, hit, language),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return StreamingResponse(
            _stream_response(payload, service, request.app.state.auth, key, cache, language),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    with tracer(__name__).start_as_current_span("gateway.chat_completion.execute") as span:
        if hit:
            result = ProviderResponse(hit.content, hit.model, hit.usage)
            provider_name = hit.provider
        else:
            result, provider_name = await service.complete(payload)
            await cache.put(key.key_id, payload, result, provider_name)
        span.set_attribute("llm.provider", provider_name)
        span.set_attribute("llm.usage.total_tokens", result.usage.total_tokens)
        await _record_completion(
            request.app.state.auth,
            key,
            provider_name,
            result.model,
            result.usage,
            language,
            cached=bool(hit),
        )
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}", created=int(time.time()), model=result.model,
        choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=result.content), finish_reason=result.finish_reason)],
        usage=result.usage or Usage(),
    ).model_dump() | {"system_fingerprint": f"gateway-{provider_name}"}


@router.get("/models")
async def models(request: Request, _: Annotated[AuthenticatedKey, Depends(require_api_key)]):
    providers = _router(request).providers
    return {"object": "list", "data": [{"id": "gateway-auto", "object": "model", "owned_by": "llm-gateway"}] + [{"id": provider.name, "object": "model", "owned_by": "llm-gateway"} for provider in providers]}


def gateway_error_response(_: Request, exc: GatewayError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content=ErrorResponse(error=ErrorBody(message=exc.message, code=exc.code)).model_dump(),
    )
