from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.api.schemas import ChatCompletionRequest, Usage


@dataclass(slots=True)
class ProviderResponse:
    content: str
    model: str
    usage: Usage
    finish_reason: str | None = "stop"


@dataclass(slots=True)
class ProviderChunk:
    content: str | None = None
    finish_reason: str | None = None
    usage: Usage | None = None


class Provider(ABC):
    name: str

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse: ...

    @abstractmethod
    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]: ...
