from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.api.schemas import ChatCompletionRequest
from app.core.errors import GatewayError, ProviderUnavailable
from app.observability.metrics import PROVIDER_LATENCY, PROVIDER_REQUESTS
from app.observability.tracing import tracer
from app.providers.base import Provider, ProviderChunk, ProviderResponse


@dataclass
class CircuitState:
    failures: int = 0
    open_until: float = 0.0


@dataclass
class ProviderRouter:
    providers: list[Provider]
    max_retries: int = 2
    circuit_failure_threshold: int = 3
    circuit_recovery_seconds: float = 30.0
    circuits: dict[str, CircuitState] = field(default_factory=dict)

    def _circuit(self, provider: Provider) -> CircuitState:
        return self.circuits.setdefault(provider.name, CircuitState())

    def _available(self, provider: Provider) -> bool:
        return self._circuit(provider).open_until <= time.monotonic()

    def _succeed(self, provider: Provider) -> None:
        self.circuits[provider.name] = CircuitState()

    def _fail(self, provider: Provider) -> None:
        state = self._circuit(provider)
        state.failures += 1
        if state.failures >= self.circuit_failure_threshold:
            state.open_until = time.monotonic() + self.circuit_recovery_seconds

    async def complete(self, request: ChatCompletionRequest) -> tuple[ProviderResponse, str]:
        last_error: GatewayError | None = None
        for provider in self.providers:
            if not self._available(provider):
                continue
            for attempt in range(self.max_retries + 1):
                try:
                    started = time.perf_counter()
                    with tracer(__name__).start_as_current_span("gateway.provider.complete") as span:
                        span.set_attribute("llm.provider", provider.name)
                        span.set_attribute("llm.model", request.model)
                        result = await provider.complete(request)
                    PROVIDER_LATENCY.labels(provider.name).observe(time.perf_counter() - started)
                    PROVIDER_REQUESTS.labels(provider.name, "success").inc()
                    self._succeed(provider)
                    return result, provider.name
                except GatewayError as exc:
                    PROVIDER_REQUESTS.labels(provider.name, "error").inc()
                    last_error = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.2 * (2**attempt))
            self._fail(provider)
        if last_error:
            raise ProviderUnavailable() from last_error
        raise ProviderUnavailable("No enabled provider is available.")

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[tuple[ProviderChunk, str]]:
        """Fallback is safe until the first output token; afterwards the selected stream is preserved."""
        last_error: GatewayError | None = None
        for provider in self.providers:
            if not self._available(provider):
                continue
            for attempt in range(self.max_retries + 1):
                emitted = False
                try:
                    started = time.perf_counter()
                    with tracer(__name__).start_as_current_span("gateway.provider.stream") as span:
                        span.set_attribute("llm.provider", provider.name)
                        span.set_attribute("llm.model", request.model)
                        async for chunk in provider.stream(request):
                            emitted = True
                            yield chunk, provider.name
                    PROVIDER_LATENCY.labels(provider.name).observe(time.perf_counter() - started)
                    PROVIDER_REQUESTS.labels(provider.name, "success").inc()
                    self._succeed(provider)
                    return
                except GatewayError as exc:
                    PROVIDER_REQUESTS.labels(provider.name, "error").inc()
                    if emitted:
                        self._fail(provider)
                        raise
                    last_error = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.2 * (2**attempt))
            self._fail(provider)
        if last_error:
            raise ProviderUnavailable() from last_error
        raise ProviderUnavailable("No enabled provider is available.")
