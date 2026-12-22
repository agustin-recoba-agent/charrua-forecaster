"""Model clients: Gemini through Google AI Studio, frontier models through OpenRouter."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import requests

RETRY_STATUSES = {429, 500, 502, 503, 504}


class LlmError(RuntimeError):
    pass


@dataclass(frozen=True)
class Reply:
    text: str
    cost_usd: float = 0.0


class Model(Protocol):
    name: str

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply: ...


def _post_with_retry(session, url, sleep, tries=4, **kwargs) -> dict:
    for attempt in range(1, tries + 1):
        response = session.post(url, timeout=300, **kwargs)
        if response.status_code < 400:
            return response.json()
        if response.status_code not in RETRY_STATUSES or attempt == tries:
            raise LlmError(f"{url} -> {response.status_code}: {response.text[:300]}")
        sleep(10 * attempt)
    raise AssertionError("unreachable")


class Gemini:
    """A Gemini model; `search=True` turns on Google Search grounding."""

    url = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, api_key: str, session=None, sleep: Callable[[float], None] = time.sleep):
        self.name = model
        self.api_key = api_key
        self.session = session or requests.Session()
        self.sleep = sleep

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply:
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if search:
            body["tools"] = [{"google_search": {}}]
        data = _post_with_retry(
            self.session,
            self.url.format(model=self.name),
            self.sleep,
            headers={"x-goog-api-key": self.api_key},
            json=body,
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as error:
            raise LlmError(f"{self.name} returned no text: {str(data)[:300]}") from error
        return Reply("".join(part.get("text", "") for part in parts))


class OpenRouter:
    """A model on OpenRouter. The key can carry a spending limit, which `remaining_usd` reads."""

    base = "https://openrouter.ai/api/v1"

    def __init__(self, model: str, api_key: str, max_tokens: int, session=None, sleep=time.sleep):
        self.name = model
        self.max_tokens = max_tokens
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.sleep = sleep

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply:
        data = _post_with_retry(
            self.session,
            f"{self.base}/chat/completions",
            self.sleep,
            json={
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": self.max_tokens,
                "usage": {"include": True},
            },
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as error:
            raise LlmError(f"{self.name} returned no text: {str(data)[:300]}") from error
        return Reply(text, float((data.get("usage") or {}).get("cost") or 0.0))

    def remaining_usd(self) -> float | None:
        """The key's remaining limit in USD, or None for a key without a limit."""
        response = self.session.get(f"{self.base}/key", timeout=30)
        if response.status_code >= 400:
            raise LlmError(f"OpenRouter key check -> {response.status_code}: {response.text[:200]}")
        remaining = response.json().get("data", {}).get("limit_remaining")
        return None if remaining is None else float(remaining)
