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
from dataclasses import asdict, fields
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import requests

from charrua_forecaster import numeric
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
            for key in ("open_time", "close_time"):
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


def run(questions: list[Question], forecaster, out: Path | None = None, frontier: bool = False) -> dict:
    rows = []
    for question in questions:
        # A multi-resolution question resolves to a list of values that the scorer does not read.
        if question.resolution in (None, "annulled", "ambiguous", "multiple_values"):
            continue
        as_of = question.open_time or question.close_time
        try:
            forecast = forecaster.forecast(question, full=frontier, as_of=as_of)
        except Exception as error:
            log.warning("backtest question %s failed: %s", question.title[:60], error)
            rows.append({"title": question.title, "error": str(error)[:200]})
            continue
        row = {
            "title": question.title,
            "type": question.type,
            "resolution": question.resolution,
            "score": score(question, forecast.value),
        }
        if question.type == BINARY:
            row["forecast"] = forecast.value
            row["brier"] = (forecast.value - (question.resolution == "yes")) ** 2
        rows.append(row)
    if out:
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    scored = [r for r in rows if "score" in r]
    briers = [r["brier"] for r in scored if "brier" in r]
    return {
        "questions": len(rows),
        "scored": len(scored),
        "failed": len(rows) - len(scored),
        "mean_score": float(np.mean([r["score"] for r in scored])) if scored else None,
        "mean_brier": float(np.mean(briers)) if briers else None,
    }
