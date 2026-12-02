from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect

from app.api.schemas import ChatCompletionRequest

DetectorFactory.seed = 0

_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def detect_language(text: str) -> str:
    """Return the supported language family, falling back predictably to English."""
    if not text.strip():
        return "en"
    if _JAPANESE.search(text):
        return "ja"
    try:
        detected = detect(text)
    except LangDetectException:
        return "en"
    return detected if detected in {"en", "fr", "ja"} else "en"


def request_language(request: ChatCompletionRequest) -> str:
    prompt = "\n".join(message.content or "" for message in request.messages)
    return detect_language(prompt)
