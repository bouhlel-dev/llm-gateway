from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from decimal import Decimal
from time import perf_counter
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from app.api.routes import gateway_error_response, router
from app.core.config import Settings, get_settings
from app.core.errors import GatewayError
from app.db.repository import GatewayRepository
from app.db.session import Database
from app.observability.metrics import ERRORS, REQUEST_LATENCY, REQUESTS
from app.observability.tracing import configure_tracing
from app.providers.http import GeminiProvider, OllamaProvider, OpenAIProvider
from app.services.auth import AuthService
from app.services.cache import CacheService, MultilingualE5Embedder
from app.services.limits import RedisTokenBucket
from app.services.routing import ProviderRouter


def _is_probe_request(scope: dict[str, Any]) -> bool:
    """Keep Prometheus scrapes and load-balancer probes out of the trace store."""
    return scope.get("path") in {"/metrics", "/healthz"}


def build_router(settings: Settings) -> ProviderRouter:
    providers = []
    for provider_name in settings.priority:
        if provider_name == "openai" and settings.openai_api_key:
            providers.append(OpenAIProvider(api_key=settings.openai_api_key.get_secret_value(), model=settings.openai_model, base_url=settings.openai_base_url, timeout_seconds=settings.provider_timeout_seconds))
        elif provider_name == "gemini" and settings.gemini_api_key:
            providers.append(GeminiProvider(api_key=settings.gemini_api_key.get_secret_value(), model=settings.gemini_model, base_url=settings.gemini_base_url, timeout_seconds=settings.provider_timeout_seconds))
        elif provider_name == "ollama":
            providers.append(OllamaProvider(model=settings.ollama_model, base_url=settings.ollama_base_url, timeout_seconds=settings.provider_timeout_seconds))
    return ProviderRouter(providers=providers, max_retries=settings.provider_max_retries, circuit_failure_threshold=settings.circuit_failure_threshold, circuit_recovery_seconds=settings.circuit_recovery_seconds)


def build_auth(settings: Settings, database: Database, redis_client: Redis) -> AuthService:
    return AuthService(
        GatewayRepository(database),
        RedisTokenBucket(redis_client),
        input_cost_per_million_usd=Decimal(str(settings.default_input_cost_per_million_usd)),
        output_cost_per_million_usd=Decimal(str(settings.default_output_cost_per_million_usd)),
    )


def build_cache(settings: Settings, database: Database, redis_client: Redis) -> CacheService:
    return CacheService(
        redis=redis_client,
        repository=GatewayRepository(database),
        embedder=MultilingualE5Embedder(settings.embedding_model, settings.embedding_dimensions, settings.embedding_timeout_seconds),
        exact_ttl_seconds=settings.exact_cache_ttl_seconds,
        semantic_ttl_seconds=settings.semantic_cache_ttl_seconds,
        semantic_threshold=settings.semantic_cache_threshold,
        semantic_enabled=settings.semantic_cache_enabled,
    )


def create_app(
    service: ProviderRouter | None = None,
    auth_service: AuthService | None = None,
    cache_service: CacheService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    configure_tracing(active_settings)
    database = Database(active_settings.database_url)
    redis_client = Redis.from_url(active_settings.redis_url, decode_responses=True)

    @asynccontextmanager
    async def lifespan(current: FastAPI):
        await database.initialize()
        # Load the embedding model while traffic is already being served, so no client waits for it.
        warming = asyncio.create_task(current.state.cache.warm())
        try:
            yield
        finally:
            warming.cancel()
            await asyncio.gather(warming, return_exceptions=True)
            await current.state.cache.drain()
            await redis_client.aclose()
            await database.close()

    app = FastAPI(
        title="LLM Gateway",
        version="0.2.0",
        lifespan=lifespan,
        telemetry={"exclude": _is_probe_request},
    )
    app.state.router = service or build_router(active_settings)
    app.state.auth = auth_service or build_auth(active_settings, database, redis_client)
    app.state.cache = cache_service or build_cache(active_settings, database, redis_client)
    app.add_exception_handler(GatewayError, gateway_error_response)
    app.include_router(router)

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            language = getattr(request.state, "language", "unknown")
            ERRORS.labels("500", language).inc()
            raise
        language = getattr(request.state, "language", "unknown")
        cache = getattr(request.state, "cache", "none")
        path = request.url.path if request.url.path in {"/v1/chat/completions", "/v1/models"} else "other"
        status = str(response.status_code)
        REQUESTS.labels(request.method, path, status, language, cache).inc()
        REQUEST_LATENCY.labels(request.method, path, language, cache).observe(perf_counter() - started)
        if response.status_code >= 400:
            ERRORS.labels(status, language).inc()
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
