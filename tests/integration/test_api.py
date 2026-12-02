from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from app.api.schemas import ChatCompletionRequest, Usage
from app.core.errors import GatewayError
from app.main import create_app
from app.providers.base import Provider, ProviderChunk, ProviderResponse
from app.services.auth import AuthenticatedKey
from app.services.routing import ProviderRouter


class StreamProvider(Provider):
    name = "test"

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        return ProviderResponse("こんにちは", "test-model", Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5))

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        yield ProviderChunk("こん", None)
        yield ProviderChunk("にちは", "stop")

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


class AuthProbe:
    def __init__(self) -> None:
        self.recorded: list[Usage] = []

    async def authenticate(self, authorization: str | None) -> AuthenticatedKey:
        assert authorization == "Bearer test-key"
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
        self.recorded.append(usage)
        return 0


class CacheMiss:
    async def get(self, scope: str, request: ChatCompletionRequest):
        return None

    async def put(self, scope: str, request: ChatCompletionRequest, response: ProviderResponse, provider: str):
        return None


async def test_openai_compatible_completion():
    auth = AuthProbe()
    app = create_app(ProviderRouter([StreamProvider()]), auth, CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={"model": "gateway-auto", "messages": [{"role": "user", "content": "こんにちは"}]},
        )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "こんにちは"
    assert response.json()["usage"]["total_tokens"] == 5
    assert auth.recorded[0].total_tokens == 5


async def test_sse_streaming_completion():
    app = create_app(ProviderRouter([StreamProvider()]), AuthProbe(), CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={"model": "gateway-auto", "stream": True, "messages": [{"role": "user", "content": "Bonjour"}]},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"content":"こん"' in response.text
    assert response.text.rstrip().endswith("data: [DONE]")


class FailingProvider(Provider):
    name = "flaky"

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        raise GatewayError("Provider 'flaky' streaming failed.", 502, "provider_connection_error")

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        raise GatewayError("Provider 'flaky' streaming failed.", 502, "provider_connection_error")
        yield ProviderChunk("never")

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


async def test_stream_surfaces_provider_failure_inside_sse():
    auth = AuthProbe()
    app = create_app(ProviderRouter([FailingProvider()], max_retries=0), auth, CacheMiss())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={"model": "gateway-auto", "stream": True, "messages": [{"role": "user", "content": "Bonjour"}]},
        )
    assert response.status_code == 200
    assert '"code":"providers_unavailable"' in response.text
    assert response.text.rstrip().endswith("data: [DONE]")
    assert auth.recorded == []
