"""Replaying resolved questions to measure forecast quality without posting anything.

Research is limited to the AskNews archive up to the question's open time, so no source can show
the outcome. Pick questions that closed after the model's training cutoff, or the model may
already know the answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import requests

from charrua_forecaster import fallback, numeric
from charrua_forecaster.pipeline import OUTSIDE_VIEW_MISSING
from charrua_forecaster.questions import BINARY, MULTIPLE_CHOICE, Question, parse_time

log = logging.getLogger(__name__)

MANIFOLD = "https://api.manifold.markets/v0"


def manifold_questions(
    session: requests.Session, limit: int, closed_after: date, min_traders: int = 50
) -> list[Question]:
    """Resolved YES/NO Manifold markets, most traded first: a public, account-free source of binary questions."""
    found: list[Question] = []
    cutoff_ms = datetime.combine(closed_after, datetime.min.time(), UTC).timestamp() * 1000
    offset = 0
    while len(found) < limit and offset <= 1000:  # the search refuses offsets past 1000
        page = session.get(
            f"{MANIFOLD}/search-markets",
            params={
                "term": "",
                "filter": "resolved",
                "contractType": "BINARY",
                "sort": "most-popular",
                "limit": 100,
                "offset": offset,
            },
            timeout=30,
        )
        page = page.json() if page.ok else None
        if not isinstance(page, list) or not page:  # the search answers an error object past its last page
            break
        offset += len(page)
        for market in page:
            if (
                market.get("resolution") in ("YES", "NO")
                and market.get("uniqueBettorCount", 0) >= min_traders
                and market.get("closeTime", 0) >= cutoff_ms
                and market.get("token", "MANA") == "MANA"
            ):
                found.append(_manifold_question(session, market))
                if len(found) == limit:
                    break
    return found


# Markets about the creator, the site or a game of chance are not like the questions in bot tournaments.
_PERSONAL = re.compile(
    r"\bmana\b|\bmanifold\b|ṁ|\bmy\b|\bI\b|\bI'(?:ll|m|ve)\b|\bme\b|convince the machine|\bbonus\b", re.IGNORECASE
)
MAX_PER_STEM = 2  # families such as daily price thresholds would otherwise dominate the sample

SORTS = ("newest", "score", "last-updated", "liquidity", "most-popular", "24-hour-vol")


def manifold_dataset(
    session: requests.Session,
    closed_after: date,
    min_traders: int = 20,
    min_days: float = 3.0,
    max_days: float = 150.0,
    as_of_fraction: float = 0.2,
) -> list[Question]:
    """A wide set of resolved Manifold yes/no markets, oldest close first, replayed shortly after they open.

    Several sort orders are merged because one search stops at offset 1,000. A market must run between
    `min_days` and `max_days` so there is time for news to matter. Each question is replayed at
    `as_of_fraction` of its life, with the market price just before that moment as `market_prob`.
    """
    cutoff_ms = datetime.combine(closed_after, datetime.min.time(), UTC).timestamp() * 1000
    found: dict[str, dict] = {}
    for sort in SORTS:
        offset = 0
        while offset <= 1000:
            page = session.get(
                f"{MANIFOLD}/search-markets",
                params={
                    "term": "",
                    "filter": "resolved",
                    "contractType": "BINARY",
                    "sort": sort,
                    "limit": 100,
                    "offset": offset,
                },
                timeout=30,
            )
            page = page.json() if page.ok else None
            if not isinstance(page, list) or not page:
                break
            offset += len(page)
            for market in page:
                days = (market.get("closeTime", 0) - market.get("createdTime", 0)) / 86_400_000
                if (
                    market.get("resolution") in ("YES", "NO")
                    and market.get("uniqueBettorCount", 0) >= min_traders
                    and market.get("closeTime", 0) >= cutoff_ms
                    and market.get("token", "MANA") == "MANA"
                    and min_days <= days <= max_days
                ):
                    found[market["id"]] = market
    questions = []
    stems: dict[str, int] = {}
    for market in sorted(found.values(), key=lambda m: m["closeTime"]):
        stem = market["question"][:25].lower()
        if _PERSONAL.search(market["question"]) or stems.get(stem, 0) >= MAX_PER_STEM:
            continue
        stems[stem] = stems.get(stem, 0) + 1
        as_of_ms = market["createdTime"] + as_of_fraction * (market["closeTime"] - market["createdTime"])
        question = _manifold_question(session, market)
        questions.append(
            replace(
                question,
                as_of=datetime.fromtimestamp(as_of_ms / 1000, UTC),
                market_prob=_price_before(session, market["id"], as_of_ms),
            )
        )
    return questions


def _price_before(session: requests.Session, market_id: str, before_ms: float) -> float | None:
    """The market probability after the last bet placed before the given time, or None without bets."""
    response = session.get(
        f"{MANIFOLD}/bets", params={"contractId": market_id, "beforeTime": int(before_ms), "limit": 1}, timeout=30
    )
    bets = response.json() if response.ok else None
    return float(bets[0]["probAfter"]) if isinstance(bets, list) and bets else None


def split_by_date(questions: list[Question], holdout_fraction: float = 0.5) -> tuple[list[Question], list[Question]]:
    """Earlier closes to tuning, the latest to the holdout. Decided before any score is looked at."""
    ordered = sorted(questions, key=lambda q: q.close_time)
    cut = round(len(ordered) * (1.0 - holdout_fraction))
    return ordered[:cut], ordered[cut:]


class CachingResearch:
    """Keeps each question's research sections in a JSON-lines file, so a rerun reads the same headlines."""

    def __init__(self, inner, path: Path) -> None:
        self.inner = inner
        self.path = path
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._rows[row["key"]] = row["sections"]

    def __call__(self, question: Question, full: bool, as_of: datetime | None, today: datetime) -> dict[str, str]:
        key = f"{question.question_id}|{as_of}"
        with self._lock:
            if key in self._rows:
                return self._rows[key]
        sections = self.inner(question, full, as_of, today)
        with self._lock:
            self._rows[key] = sections
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "sections": sections}) + "\n")
        return sections


def _manifold_question(session: requests.Session, market: dict) -> Question:
    detail = session.get(f"{MANIFOLD}/market/{market['id']}", timeout=30).json()
    return Question(
        post_id=0,
        question_id=int(hashlib.sha1(market["id"].encode()).hexdigest()[:8], 16),
        type=BINARY,
        title=market["question"],
        url=market["url"],
        description=detail.get("textDescription", ""),
        open_time=datetime.fromtimestamp(market["createdTime"] / 1000, UTC),
        close_time=datetime.fromtimestamp(market["closeTime"] / 1000, UTC),
        resolution=market["resolution"].lower(),
        tournament="manifold",
    )


def save(questions: list[Question], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for question in questions:
            row = asdict(question)
            for key in ("open_time", "close_time", "as_of", "my_forecast_time"):
                row[key] = row[key].isoformat() if row[key] else None
            handle.write(json.dumps(row) + "\n")


def load(path: Path) -> list[Question]:
    names = {f.name for f in fields(Question)}
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = {k: v for k, v in json.loads(line).items() if k in names}
            row["options"] = tuple(row.get("options") or ())
            row["open_time"], row["close_time"] = parse_time(row.get("open_time")), parse_time(row.get("close_time"))
            row["as_of"] = parse_time(row.get("as_of"))
            row["my_forecast_time"] = parse_time(row.get("my_forecast_time"))
            row["my_forecast_values"] = tuple(row.get("my_forecast_values") or ())
            questions.append(Question(**row))
    return questions


def score(question: Question, value) -> float:
    """Log score against chance: 0 is a uniform guess, 100 is full confidence in the right outcome."""
    if question.type == BINARY:
        p = value if question.resolution == "yes" else 1.0 - value
        return 100.0 * (math.log2(p) + 1.0)
    if question.type == MULTIPLE_CHOICE:
        n = len(question.options)
        return 100.0 * (math.log(value[question.resolution]) / math.log(n) + 1.0)
    masses = numeric.pmf(value)
    bins = question.cdf_size - 1
    p = masses[numeric.outcome_bin(question.resolution, question)]
    return 100.0 * (math.log(p * bins) / math.log(bins))


def _replay(question: Question, forecaster, frontier: bool) -> dict | None:
    """One scored row for a question, an error row when every run failed, or None when it cannot be scored."""
    # A multi-resolution question resolves to a list of values that the scorer does not read.
    if question.resolution in (None, "annulled", "ambiguous", "multiple_values"):
        return None
    as_of = question.as_of or question.open_time or question.close_time
    try:
        forecast = forecaster.forecast(question, full=frontier, as_of=as_of)
    except Exception as error:
        log.warning("backtest question %s failed: %s", question.title[:60], error)
        return {"title": question.title, "error": str(error)[:200]}
    row = {
        "title": question.title,
        "type": question.type,
        "resolution": question.resolution,
        "score": score(question, forecast.value),
    }
    if question.type == BINARY:
        row["forecast"] = forecast.value
        row["brier"] = (forecast.value - (question.resolution == "yes")) ** 2
        # Raw material for offline candidate changes: nothing here needs another model request.
        row["members"] = [m.value for m in forecast.members if m.value is not None]
        row["base_rate"] = fallback.base_rate(forecast.outside_view)
        row["market"] = question.market_prob
        row["close_time"] = question.close_time.isoformat() if question.close_time else None
        # A row whose outside view failed or that has fewer than three runs is rerun later, not scored.
        row["complete"] = forecast.outside_view != OUTSIDE_VIEW_MISSING and len(row["members"]) >= 3
    return row


def run(
    questions: list[Question], forecaster, out: Path | None = None, frontier: bool = False, workers: int = 1
) -> dict:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        replayed = list(pool.map(lambda q: _replay(q, forecaster, frontier), questions))
    rows = [row for row in replayed if row is not None]
    if out:
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    scored = [r for r in rows if "score" in r]
    briers = [r["brier"] for r in scored if "brier" in r]
    return {
        "questions": len(rows),
        "scored": len(scored),
        "failed": len(rows) - len(scored),
        "incomplete": sum(1 for r in scored if r.get("complete") is False),
        "mean_score": float(np.mean([r["score"] for r in scored])) if scored else None,
        "mean_brier": float(np.mean(briers)) if briers else None,
    }
