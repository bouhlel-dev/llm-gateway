from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.api.schemas import ChatCompletionRequest, Usage
from app.main import create_app
from app.providers.base import Provider, ProviderChunk, ProviderResponse
from app.services.auth import AuthenticatedKey
from app.services.routing import ProviderRouter


class EchoProvider(Provider):
    name = "echo"

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        return ProviderResponse("Paris", "echo-model", Usage(prompt_tokens=4, completion_tokens=1, total_tokens=5))

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        yield ProviderChunk("Paris", "stop")

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


class AuthProbe:
    def __init__(self) -> None:
        self.languages: list[str] = []

    async def authenticate(self, authorization: str | None) -> AuthenticatedKey:
        return AuthenticatedKey("test", "gwk_test", 60, 1000, 10)

    async def record_usage(
        self,
        key: AuthenticatedKey,
        provider: str,
        model: str,
        usage: Usage,
        *,
        cached: bool = False,
        language: str = "unknown",
    ) -> int:
        self.languages.append(language)
        return 0


class CacheMiss:
    async def get(self, scope: str, request: ChatCompletionRequest):
        return None

    async def put(self, scope: str, request: ChatCompletionRequest, response: ProviderResponse, provider: str):
        return None


async def _complete(client: httpx.AsyncClient, content: str) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer test-key"},
        json={"model": "gateway-auto", "messages": [{"role": "user", "content": content}]},
    )
    assert response.status_code == 200


async def test_metrics_expose_language_labelled_cache_and_token_series():
    app = create_app(ProviderRouter([EchoProvider()]), AuthProbe(), CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _complete(client, "Quelle est la capitale de la France ?")
        await _complete(client, "What is the capital of France?")
        metrics = await client.get("/metrics")

    body = metrics.text
    assert metrics.status_code == 200
    assert 'gateway_cache_lookups_total{language="fr",result="miss"}' in body
    assert 'gateway_cache_lookups_total{language="en",result="miss"}' in body
    assert 'gateway_tokens_total{cache="miss",language="fr",provider="echo",type="completion"}' in body
    assert "gateway_requests_total{" in body


async def test_record_usage_receives_detected_language():
    auth = AuthProbe()
    app = create_app(ProviderRouter([EchoProvider()]), auth, CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _complete(client, "Quelle est la capitale de la France ?")

    assert auth.languages == ["fr"]


async def test_metrics_endpoint_needs_no_api_key():
    app = create_app(ProviderRouter([EchoProvider()]), AuthProbe(), CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert "gateway_request_latency_seconds" in response.text


async def test_probe_endpoints_do_not_generate_spans():
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    if trace.get_tracer_provider() is not provider:
        pytest.skip("Another test already installed the global tracer provider.")

    app = create_app(ProviderRouter([EchoProvider()]), AuthProbe(), CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/metrics")
        await client.get("/healthz")
        await _complete(client, "Quelle est la capitale de la France ?")

    names = {span.name for span in exporter.get_finished_spans()}
    assert "gateway.chat_completion" in names
    assert not [name for name in names if "/metrics" in name or "/healthz" in name]
