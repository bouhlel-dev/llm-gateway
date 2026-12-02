from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from app.api.schemas import ChatCompletionRequest, ChatMessage, Usage
from app.core.errors import GatewayError, ProviderUnavailable
from app.providers.base import Provider, ProviderChunk, ProviderResponse
from app.services.routing import ProviderRouter


class FakeProvider(Provider):
    def __init__(self, name: str, failures: int = 0, content: str = "ok") -> None:
        self.name, self.failures, self.content, self.calls = name, failures, content, 0

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise GatewayError("upstream failed")
        return ProviderResponse(self.content, self.name, Usage())

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        result = await self.complete(request)
        yield ProviderChunk(result.content, "stop")

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


@pytest.fixture
def payload() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="gateway-auto", messages=[ChatMessage(role="user", content="Bonjour")])


async def test_falls_back_in_priority_order(payload: ChatCompletionRequest):
    primary, secondary = FakeProvider("primary", failures=1), FakeProvider("secondary", content="bonjour")
    router = ProviderRouter([primary, secondary], max_retries=0)
    response, provider = await router.complete(payload)
    assert response.content == "bonjour"
    assert provider == "secondary"
    assert primary.calls == secondary.calls == 1


async def test_retries_before_fallback(payload: ChatCompletionRequest):
    primary = FakeProvider("primary", failures=1, content="recovered")
    router = ProviderRouter([primary], max_retries=1)
    response, _ = await router.complete(payload)
    assert response.content == "recovered"
    assert primary.calls == 2


async def test_circuit_skips_failed_provider(payload: ChatCompletionRequest):
    failed, fallback = FakeProvider("failed", failures=99), FakeProvider("fallback")
    router = ProviderRouter([failed, fallback], max_retries=0, circuit_failure_threshold=1)
    await router.complete(payload)
    await router.complete(payload)
    assert failed.calls == 1
    assert fallback.calls == 2


async def test_no_provider_is_a_clean_error(payload: ChatCompletionRequest):
    with pytest.raises(ProviderUnavailable):
        await ProviderRouter([]).complete(payload)
