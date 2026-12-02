from __future__ import annotations

from app.api.schemas import ChatCompletionRequest
from app.providers.http import GeminiProvider


def _provider() -> GeminiProvider:
    return GeminiProvider(api_key="secret", model="gemini-test", base_url="https://example.test/v1beta", timeout_seconds=5)


def test_stream_url_keeps_single_query_string():
    url = f"{_provider().base_url}{_provider()._path('streamGenerateContent', '&alt=sse')}"
    assert url.count("?") == 1
    assert url.endswith(":streamGenerateContent?key=secret&alt=sse")


def test_text_tolerates_chunks_without_candidates():
    provider = _provider()
    assert provider._text({"candidates": []}) == ""
    assert provider._text({}) == ""
    assert provider._text({"candidates": [{"content": {"parts": [{"text": "Paris"}]}}]}) == "Paris"


def test_payload_drops_system_role_for_contents():
    request = ChatCompletionRequest(
        model="gateway-auto",
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "bonjour"},
        ],
    )
    payload = _provider()._payload(request)
    assert [item["role"] for item in payload["contents"]] == ["user"]
    assert payload["systemInstruction"]["parts"][0]["text"] == "be brief"
