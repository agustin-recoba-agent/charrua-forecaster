"""Free research sources, run in parallel. A failing source never stops the forecast."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

import requests

from charrua_forecaster import prompts
from charrua_forecaster.llm import GroundingRefused, Model
from charrua_forecaster.questions import CONTINUOUS, Question
from charrua_forecaster.websearch import PageFetcher, WebSearch

log = logging.getLogger(__name__)

SECTION_CHARS = 6000
PAGE_CHARS = 3000
MAX_PAGES = 3
NEWS_ITEMS = 10
NEWS_LOOKBACK_DAYS = 30
GOOGLE_NEWS = "https://news.google.com/rss/search"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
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
    # Free web search (SearXNG). The grounded Gemini calls below run only when `gemini_search` is on.
    web: WebSearch | None = None
    # Reads the resolution-source pages; built from the session when not given.
    fetcher: PageFetcher | None = None
    # Grounded Gemini calls this process may spend, shared by every question. Each question uses up to two.
    # They run only with WEB_SEARCH=gemini, because a free key answers each one with a 429.
    gemini_search: bool = False
    search_budget: int = 10
    # Keyless news and encyclopedia sources: the fallback when grounding is refused, and in backtests
    # the only research besides AskNews. Set False to reproduce the earlier baseline.
    free_news: bool = True
    _search_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.fetcher is None:
            self.fetcher = PageFetcher(self.session)

    def __call__(self, question: Question, full: bool, as_of: datetime | None, today: datetime) -> dict[str, str]:
        """Research sections by source name.

        With `as_of` set (backtests) only the AskNews archive up to that moment runs, so no source
        can show the outcome.
        """
        if as_of is not None:
            jobs = {"News archive (AskNews)": lambda: self._asknews_archive(question, as_of)}
            if self.free_news:
                jobs["Headlines (Google News)"] = lambda: self._headlines(question, as_of, as_of)
            return self._run(jobs)
        jobs: dict[str, Callable[[], str]] = {
            "Latest news (AskNews)": lambda: self._asknews_latest(question),
            "Web search (SearXNG)": lambda: self._web(question, today),
            "Web search (Gemini)": lambda: self._search(prompts.search_brief(question, today)),
            "Resolution source pages": lambda: self._pages(question),
            "Manifold markets": lambda: self._manifold(question),
            "Polymarket markets": lambda: self._polymarket(question),
        }
        if self.free_news:
            jobs["Headlines (Google News)"] = lambda: self._headlines(question, None, today)
            jobs["Encyclopedia (Wikipedia)"] = lambda: self._wikipedia(question)
        if full:
            jobs["News archive (AskNews)"] = lambda: self._asknews_archive(question, None)
        if question.type in CONTINUOUS:
            jobs["Economic series (FRED)"] = lambda: self._fred(question)
        sections = self._run(jobs)
        if self._can_search():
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
        except GroundingRefused as error:  # expected on a free key: the keyless sources cover for it
            log.info("research source %s skipped: %s", name, error)
            return ""
        except Exception as error:  # one source failing must not cost the forecast
            log.warning("research source %s failed: %s", name, error)
            return ""

    def _asknews_latest(self, question: Question) -> str:
        return self.asknews.latest(question.title) if self.asknews else ""

    def _asknews_archive(self, question: Question, until: datetime | None) -> str:
        return self.asknews.archive(question.title, until) if self.asknews else ""

    def _can_search(self) -> bool:
        return (
            self.gemini_search
            and self.search_model is not None
            and not getattr(self.search_model, "grounding_refused", False)
            and self.search_budget > 0
        )

    def _search(self, prompt: str) -> str:
        """One grounded call, taken from the budget shared by every question in this process."""
        with self._search_lock:
            if not self._can_search():
                return ""
            self.search_budget -= 1
        return self.search_model.complete(prompt, temperature=0.2, search=True).text

    def _web(self, question: Question, today: datetime) -> str:
        """Dated web results and the text of the best pages. Live only: the pages can show an outcome."""
        return self.web.research(web_queries(question.title, today), today) if self.web else ""

    def _headlines(self, question: Question, as_of: datetime | None, today: datetime) -> str:
        """Recent headlines from Google News RSS (no key). With `as_of` it only sees what came before."""
        query = f"{keywords(question.title, 8)} after:{today - timedelta(days=NEWS_LOOKBACK_DAYS):%Y-%m-%d}"
        if as_of is not None:
            query += f" before:{as_of:%Y-%m-%d}"
        for attempt in (1, 2):  # a shared runner address is sometimes rate limited for a moment
            response = self.session.get(
                GOOGLE_NEWS,
                params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                timeout=20,
                headers={"User-Agent": USER_AGENT},
            )
            if response.status_code not in (429, 503) or attempt == 2:
                break
            time.sleep(4)
        response.raise_for_status()
        return headlines_from_rss(response.text, NEWS_ITEMS)

    def _wikipedia(self, question: Question) -> str:
        """Introductions of the best-matching Wikipedia pages. Current text, so it never runs in a backtest."""
        response = self.session.get(
            WIKIPEDIA,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": keywords(question.title, 8),
                "gsrlimit": 2,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 1200,
                "format": "json",
            },
            timeout=20,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        pages = sorted((response.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        return "\n\n".join(f"{page['title']}: {page['extract'].strip()}" for page in pages if page.get("extract"))

    def _pages(self, question: Question) -> str:
        text = " ".join((question.resolution_criteria, question.fine_print, question.description))
        urls = [url.rstrip(".,;") for url in _URL.findall(text) if not any(h in url for h in _SKIP_HOSTS)]
        pages = []
        for url in list(dict.fromkeys(urls))[:MAX_PAGES]:
            body = self._safe(lambda url=url: self.fetcher.text(url), url)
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


def web_queries(title: str, today: datetime) -> list[str]:
    """Three searches: the key words, the key words with the month (for the latest news), the full title."""
    queries = [keywords(title, 10), f"{keywords(title, 6)} latest news {today:%B %Y}", " ".join(title.split()[:16])]
    return list(dict.fromkeys(q for q in queries if q.strip()))


def headlines_from_rss(xml_text: str, count: int) -> str:
    """One line per item: date, title, outlet. Google News titles already end with the outlet name."""
    lines = []
    for item in ET.fromstring(xml_text).iter("item"):
        title = (item.findtext("title") or "").strip()
        published = item.findtext("pubDate")
        try:
            day = f"{parsedate_to_datetime(published):%Y-%m-%d}" if published else "undated"
        except (TypeError, ValueError):
            day = "undated"
        if title:
            lines.append(f"{day}: {title}")
        if len(lines) == count:
            break
    return "\n".join(lines)


def _market_lines(lines: list[str]) -> str:
    if not lines:
        return ""
    return "Found by keyword search; check that each market asks the same thing.\n" + "\n".join(lines[:5])


def render(sections: dict[str, str]) -> str:
    if not sections:
        return "(no research available)"
    return "\n\n".join(f"## {name}\n{body}" for name, body in sections.items())
