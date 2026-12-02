from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.api.schemas import ChatCompletionRequest, ChatMessage, Usage
from app.core.errors import GatewayError
from app.providers.base import Provider, ProviderChunk, ProviderResponse


def _clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


def _usage(data: dict[str, Any]) -> Usage:
    source = data.get("usage", data.get("usageMetadata", {}))
    prompt = source.get(
        "prompt_tokens", source.get("prompt_token_count", source.get("promptTokenCount", 0))
    ) or 0
    completion = source.get(
        "completion_tokens",
        source.get("candidates_token_count", source.get("candidatesTokenCount", 0)),
    ) or 0
    return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


class HTTPProvider(Provider):
    def __init__(self, name: str, base_url: str, timeout_seconds: float) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.request(method, f"{self.base_url}{path}", **kwargs)
                response.raise_for_status()
                return response
        except httpx.TimeoutException as exc:
            raise GatewayError(f"Provider '{self.name}' timed out.", 504, "provider_timeout") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise GatewayError(
                f"Provider '{self.name}' returned HTTP {exc.response.status_code}: {detail}",
                502,
                "provider_http_error",
            ) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(f"Provider '{self.name}' connection failed.", 502, "provider_connection_error") from exc


class OpenAIProvider(HTTPProvider):
    def __init__(self, *, api_key: str, model: str, **kwargs: Any) -> None:
        super().__init__(name="openai", **kwargs)
        self.api_key = api_key
        self.model = model

    def _payload(self, request: ChatCompletionRequest, stream: bool) -> dict[str, Any]:
        return _clean_payload(
            {
                "model": self.model if request.model in {"gateway-auto", "auto"} else request.model,
                "messages": [message.model_dump(exclude_none=True) for message in request.messages],
                "stream": stream,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "top_p": request.top_p,
                "stop": request.stop,
                "user": request.user,
            }
        )

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        response = await self._request("POST", "/chat/completions", headers=self._headers, json=self._payload(request, False))
        data = response.json()
        choice = data["choices"][0]
        return ProviderResponse(
            content=choice["message"].get("content") or "",
            model=data.get("model", self.model),
            usage=_usage(data),
            finish_reason=choice.get("finish_reason"),
        )

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", f"{self.base_url}/chat/completions", headers=self._headers, json=self._payload(request, True)) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            return
                        item = json.loads(data)
                        if item.get("usage"):
                            yield ProviderChunk(usage=_usage(item))
                            continue
                        choice = item.get("choices", [{}])[0]
                        yield ProviderChunk(choice.get("delta", {}).get("content"), choice.get("finish_reason"))
        except httpx.TimeoutException as exc:
            raise GatewayError(f"Provider '{self.name}' timed out.", 504, "provider_timeout") from exc
        except httpx.HTTPError as exc:
            raise GatewayError(f"Provider '{self.name}' streaming failed.", 502, "provider_connection_error") from exc

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


class OllamaProvider(HTTPProvider):
    def __init__(self, *, model: str, **kwargs: Any) -> None:
        super().__init__(name="ollama", **kwargs)
        self.model = model

    def _payload(self, request: ChatCompletionRequest, stream: bool) -> dict[str, Any]:
        options = _clean_payload({"temperature": request.temperature, "top_p": request.top_p, "num_predict": request.max_tokens})
        return _clean_payload(
            {"model": self.model if request.model in {"gateway-auto", "auto"} else request.model,
             "messages": [message.model_dump(exclude_none=True) for message in request.messages], "stream": stream,
             "options": options or None}
        )

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        response = await self._request("POST", "/api/chat", json=self._payload(request, False))
        data = response.json()
        return ProviderResponse(
            content=data.get("message", {}).get("content", ""), model=data.get("model", self.model),
            usage=Usage(prompt_tokens=data.get("prompt_eval_count", 0), completion_tokens=data.get("eval_count", 0), total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0)),
            finish_reason="stop" if data.get("done", False) else None,
        )

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=self._payload(request, True)) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            item = json.loads(line)
                            usage = None
                            if item.get("done"):
                                prompt = item.get("prompt_eval_count", 0)
                                completion = item.get("eval_count", 0)
                                usage = Usage(
                                    prompt_tokens=prompt,
                                    completion_tokens=completion,
                                    total_tokens=prompt + completion,
                                )
                            yield ProviderChunk(
                                item.get("message", {}).get("content"),
                                "stop" if item.get("done") else None,
                                usage,
                            )
        except httpx.TimeoutException as exc:
            raise GatewayError(f"Provider '{self.name}' timed out.", 504, "provider_timeout") from exc
        except httpx.HTTPError as exc:
            raise GatewayError(f"Provider '{self.name}' streaming failed.", 502, "provider_connection_error") from exc

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)


class GeminiProvider(HTTPProvider):
    def __init__(self, *, api_key: str, model: str, **kwargs: Any) -> None:
        super().__init__(name="gemini", **kwargs)
        self.api_key = api_key
        self.model = model

    def _contents(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        return [{"role": "model" if item.role == "assistant" else "user", "parts": [{"text": item.content or ""}]} for item in messages if item.role != "system"]

    def _payload(self, request: ChatCompletionRequest) -> dict[str, Any]:
        system = "\n".join(item.content or "" for item in request.messages if item.role == "system")
        payload: dict[str, Any] = {"contents": self._contents(request.messages)}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        generation = _clean_payload({"temperature": request.temperature, "topP": request.top_p, "maxOutputTokens": request.max_tokens})
        if generation:
            payload["generationConfig"] = generation
        return payload

    def _path(self, suffix: str, query: str = "") -> str:
        return f"/models/{self.model}:{suffix}?key={self.api_key}{query}"

    @staticmethod
    def _text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or [{}]
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(part.get("text", "") for part in parts)

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        response = await self._request("POST", self._path("generateContent"), json=self._payload(request))
        data = response.json()
        return ProviderResponse(content=self._text(data), model=self.model, usage=_usage(data))

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream(
                    "POST", f"{self.base_url}{self._path('streamGenerateContent', '&alt=sse')}", json=self._payload(request)
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            item = json.loads(line[6:])
                            yield ProviderChunk(self._text(item), usage=_usage(item))
            yield ProviderChunk(finish_reason="stop")
        except httpx.TimeoutException as exc:
            raise GatewayError(f"Provider '{self.name}' timed out.", 504, "provider_timeout") from exc
        except httpx.HTTPError as exc:
            raise GatewayError(f"Provider '{self.name}' streaming failed.", 502, "provider_connection_error") from exc

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ProviderChunk]:
        return self._stream(request)
