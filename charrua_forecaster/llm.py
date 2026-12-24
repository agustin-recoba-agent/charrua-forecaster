"""Model clients: Gemini through Google AI Studio, frontier models through OpenRouter."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import requests

RETRY_STATUSES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT = 120  # seconds for one HTTP call; a hung call must not eat the whole run
MAX_WAIT = 60  # longest single backoff sleep, seconds
RETRY_BUDGET = 150  # most time one call may spend retrying, seconds
_RETRY_HINT = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


class LlmError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class GroundingRefused(LlmError):
    """The key has no quota for Google Search grounding (the free tier has none on Gemini 3 and newer)."""


class QuotaExhausted(LlmError):
    """A daily quota is spent. Waiting inside this run will not help."""


class RateLimiter:
    """Spaces the start of requests at least 60/rpm seconds apart, across threads."""

    def __init__(self, rpm: float, clock: Callable[[], float] = time.monotonic, sleep=time.sleep) -> None:
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.clock = clock
        self.sleep = sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            self.sleep(start - now)


@dataclass(frozen=True)
class Reply:
    text: str
    cost_usd: float = 0.0
    model: str = ""  # the model that answered, when a pool picked it


class Model(Protocol):
    name: str

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply: ...


def _post_with_retry(
    session,
    url,
    sleep,
    tries=4,
    limiter: RateLimiter | None = None,
    clock: Callable[[], float] = time.monotonic,
    timeout: float = REQUEST_TIMEOUT,
    budget: float = RETRY_BUDGET,
    **kwargs,
) -> dict:
    """POST with a bounded backoff: it honours the server's retry hint and gives up after `budget` seconds."""
    started = clock()
    for attempt in range(1, tries + 1):
        if limiter:
            limiter.wait()
        status, detail = None, ""
        try:
            response = session.post(url, timeout=timeout, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as error:
            detail = f"{type(error).__name__}: {str(error)[:200]}"
        else:
            if response.status_code < 400:
                return response.json()
            status, detail = response.status_code, response.text[:300]
            if status == 429 and ("PerDay" in response.text or "per day" in response.text.lower()):
                raise QuotaExhausted(f"{url} -> 429: {detail}", status)
            if status not in RETRY_STATUSES:
                raise LlmError(f"{url} -> {status}: {detail}", status)
        hint = _RETRY_HINT.search(detail if status is None else response.text)
        delay = min(float(hint.group(1)) + 1 if hint else 5.0 * 2**attempt, MAX_WAIT)
        if attempt == tries or clock() - started + delay > budget:
            raise LlmError(f"{url} -> {status or 'no answer'}: {detail}", status)
        sleep(delay)
    raise AssertionError("unreachable")


class Gemini:
    """A Gemini model; `search=True` turns on Google Search grounding."""

    url = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        model: str,
        api_key: str,
        session=None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: RateLimiter | None = None,
        timeout: float = REQUEST_TIMEOUT,
        retry_budget: float = RETRY_BUDGET,
    ):
        self.name = model
        self.timeout = timeout
        self.retry_budget = retry_budget
        self.api_key = api_key
        self.session = session or requests.Session()
        self.sleep = sleep
        self.limiter = limiter
        # Set once per process: later calls fail at once instead of repeating a call that cannot work.
        self.grounding_refused = False
        self.daily_exhausted = False

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply:
        if search and self.grounding_refused:
            raise GroundingRefused("Search grounding was refused earlier in this run")
        if self.daily_exhausted:
            raise QuotaExhausted("The daily Gemini quota is spent")
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if search:
            body["tools"] = [{"google_search": {}}]
        try:
            data = _post_with_retry(
                self.session,
                self.url.format(model=self.name),
                self.sleep,
                # A refused grounded call has no quota to wait for, so it is tried once.
                tries=1 if search else 4,
                limiter=self.limiter,
                timeout=self.timeout,
                budget=self.retry_budget,
                headers={"x-goog-api-key": self.api_key},
                json=body,
            )
        except QuotaExhausted:
            self.daily_exhausted = True
            raise
        except LlmError as error:
            if search and error.status == 429:
                self.grounding_refused = True
                raise GroundingRefused(str(error)) from error
            raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as error:
            raise LlmError(f"{self.name} returned no text: {str(data)[:300]}") from error
        return Reply("".join(part.get("text", "") for part in parts), model=self.name)


class GeminiPool:
    """Gemini models in order of preference, used as one model.

    Free-tier quotas count per model, so a model whose daily quota is spent, or that is overloaded,
    hands the call to the next one. Each call starts at the first model that is still usable.
    """

    def __init__(self, models: list[Gemini]) -> None:
        if not models:
            raise ValueError("a pool needs at least one model")
        self.models = models
        self.name = models[0].name

    @property
    def grounding_refused(self) -> bool:
        return all(model.grounding_refused for model in self.models)

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply:
        failures: list[str] = []
        for model in self.models:
            if model.daily_exhausted or (search and model.grounding_refused):
                continue
            try:
                return model.complete(prompt, temperature, search)
            except GroundingRefused:
                # Grounding is a property of the key's tier, not of one model: stop asking the others.
                for other in self.models:
                    other.grounding_refused = True
                raise
            except LlmError as error:
                failures.append(f"{model.name}: {str(error)[:120]}")
        if search:
            raise GroundingRefused("no model in the pool can ground")
        raise QuotaExhausted("every Gemini model failed or has no quota left: " + "; ".join(failures))


class CachingModel:
    """Wraps a model and keeps every answer in a JSON-lines file, so a repeated prompt is never sent twice.

    The key is the model name, the temperature and the prompt. A failed call is not stored.
    """

    def __init__(self, inner: Model, path) -> None:
        self.inner = inner
        self.name = inner.name
        self.path = path
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._answers: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._answers[row["key"]] = row

    @property
    def grounding_refused(self) -> bool:
        return getattr(self.inner, "grounding_refused", False)

    def complete(self, prompt: str, temperature: float, search: bool = False) -> Reply:
        key = hashlib.sha256(f"{self.name}|{temperature}|{search}|{prompt}".encode()).hexdigest()
        with self._lock:
            cached = self._answers.get(key)
            if cached:
                self.hits += 1
        if cached:
            return Reply(cached["text"], model=cached["model"])
        reply = self.inner.complete(prompt, temperature, search)
        row = {"key": key, "model": reply.model or self.name, "temperature": temperature, "text": reply.text}
        with self._lock:
            self.misses += 1
            self._answers[key] = row
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        return reply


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
