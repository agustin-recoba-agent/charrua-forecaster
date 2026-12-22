"""Free research sources, run in parallel. A failing source never stops the forecast."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

import requests

from charrua_forecaster import prompts
from charrua_forecaster.llm import Model
from charrua_forecaster.questions import CONTINUOUS, Question

log = logging.getLogger(__name__)

SECTION_CHARS = 6000
PAGE_CHARS = 3000
MAX_PAGES = 3
USER_AGENT = "Mozilla/5.0 (compatible; charrua-forecaster research fetcher)"
_URL = re.compile(r"https?://[^\s)\]>\"']+")
_SKIP_HOSTS = ("metaculus.com", "mantic.com")
_STOPWORDS = set(
    "a an the of in on at by for to from will be is are was were and or than more less before after "
    "any with this that what which who how many much does do did between".split()
)


class AskNews:
    """AskNews news search. The free plan counts a latest-news call as 1 and an archive call as 5."""

    def __init__(self, client_id: str, secret: str) -> None:
        from asknews_sdk import AskNewsSDK

        self.sdk = AskNewsSDK(client_id=client_id, client_secret=secret, scopes={"news"})

    def latest(self, query: str) -> str:
        return self.sdk.news.search_news(
            query=query, n_articles=8, return_type="string", strategy="latest news"
        ).as_string

    def archive(self, query: str, until: datetime | None = None) -> str:
        return self.sdk.news.search_news(
            query=query,
            n_articles=10,
            return_type="string",
            historical=True,
            method="nl",
            end_timestamp=int(until.timestamp()) if until else None,
        ).as_string


@dataclass
class Researcher:
    session: requests.Session
    search_model: Model | None = None
    asknews: AskNews | None = None
    fred_api_key: str = ""

    def __call__(self, question: Question, full: bool, as_of: datetime | None, today: datetime) -> dict[str, str]:
        """Research sections by source name.

        With `as_of` set (backtests) only the AskNews archive up to that moment runs, so no source
        can show the outcome.
        """
        if as_of is not None:
            jobs = {"News archive (AskNews)": lambda: self._asknews_archive(question, as_of)}
            return self._run(jobs)
        jobs: dict[str, Callable[[], str]] = {
            "Latest news (AskNews)": lambda: self._asknews_latest(question),
            "Web search (Gemini)": lambda: self._search(prompts.search_brief(question, today)),
            "Resolution source pages": lambda: self._pages(question),
            "Manifold markets": lambda: self._manifold(question),
            "Polymarket markets": lambda: self._polymarket(question),
        }
        if full:
            jobs["News archive (AskNews)"] = lambda: self._asknews_archive(question, None)
        if question.type in CONTINUOUS:
            jobs["Economic series (FRED)"] = lambda: self._fred(question)
        sections = self._run(jobs)
        if self.search_model is not None:
            gaps = self._safe(lambda: self._search(prompts.gap_fill(question, render(sections), today)), "gap fill")
            if gaps:
                sections["Gap fill (Gemini)"] = gaps
        return sections

    def _run(self, jobs: dict[str, Callable[[], str]]) -> dict[str, str]:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {name: pool.submit(self._safe, job, name) for name, job in jobs.items()}
        return {name: future.result()[:SECTION_CHARS] for name, future in futures.items() if future.result()}

    @staticmethod
    def _safe(job: Callable[[], str], name: str) -> str:
        try:
            return (job() or "").strip()
        except Exception as error:  # one source failing must not cost the forecast
            log.warning("research source %s failed: %s", name, error)
            return ""

    def _asknews_latest(self, question: Question) -> str:
        return self.asknews.latest(question.title) if self.asknews else ""

    def _asknews_archive(self, question: Question, until: datetime | None) -> str:
        return self.asknews.archive(question.title, until) if self.asknews else ""

    def _search(self, prompt: str) -> str:
        if self.search_model is None:
            return ""
        return self.search_model.complete(prompt, temperature=0.2, search=True).text

    def _pages(self, question: Question) -> str:
        text = " ".join((question.resolution_criteria, question.fine_print, question.description))
        urls = [url.rstrip(".,;") for url in _URL.findall(text) if not any(h in url for h in _SKIP_HOSTS)]
        pages = []
        for url in list(dict.fromkeys(urls))[:MAX_PAGES]:
            body = self._safe(lambda url=url: _page_text(self.session, url), url)
            if body:
                pages.append(f"{url}\n{body[:PAGE_CHARS]}")
        return "\n\n".join(pages)

    def _manifold(self, question: Question) -> str:
        response = self.session.get(
            "https://api.manifold.markets/v0/search-markets",
            params={"term": keywords(question.title), "filter": "open", "contractType": "BINARY", "limit": 5},
            timeout=20,
        )
        response.raise_for_status()
        lines = [f"{m['question']} -> {m['probability']:.0%}" for m in response.json() if "probability" in m]
        return _market_lines(lines)

    def _polymarket(self, question: Question) -> str:
        response = self.session.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": keywords(question.title), "limit_per_type": 5},
            timeout=20,
        )
        response.raise_for_status()
        lines = []
        for event in response.json().get("events") or []:
            for market in event.get("markets") or []:
                prices = json.loads(market.get("outcomePrices") or "[]")
                if prices and not market.get("closed"):
                    lines.append(f"{market.get('question')} -> Yes {float(prices[0]):.0%}")
        return _market_lines(lines)

    def _fred(self, question: Question) -> str:
        if not self.fred_api_key:
            return ""
        base = "https://api.stlouisfed.org/fred"
        common = {"api_key": self.fred_api_key, "file_type": "json"}
        found = self.session.get(
            f"{base}/series/search",
            params={**common, "search_text": keywords(question.title), "limit": 2, "order_by": "popularity"},
            timeout=20,
        ).json()
        blocks = []
        for series in found.get("seriess", []):
            observations = self.session.get(
                f"{base}/series/observations",
                params={**common, "series_id": series["id"], "sort_order": "desc", "limit": 12},
                timeout=20,
            ).json()
            values = ", ".join(f"{o['date']}: {o['value']}" for o in observations.get("observations", []))
            blocks.append(f"{series['id']} ({series['title']}, {series.get('units', '')}): {values}")
        return "\n".join(blocks)


def keywords(title: str, count: int = 6) -> str:
    words = [w for w in re.findall(r"[\w'-]+", title) if w.lower() not in _STOPWORDS and not w.isdigit()]
    return " ".join(words[:count])


def _market_lines(lines: list[str]) -> str:
    if not lines:
        return ""
    return "Found by keyword search; check that each market asks the same thing.\n" + "\n".join(lines[:5])


def _page_text(session: requests.Session, url: str) -> str:
    response = session.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", response.text)
    return re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", html)).strip()


def render(sections: dict[str, str]) -> str:
    if not sections:
        return "(no research available)"
    return "\n\n".join(f"## {name}\n{body}" for name, body in sections.items())
