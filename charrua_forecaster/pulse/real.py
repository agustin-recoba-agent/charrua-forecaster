"""Score the forecasters on questions whose results were published on the question pages.

The pages list results for only part of each group, so this is a small sample next to the backtest. It checks two
things the rebuilt backtest cannot: that a rebuilt question reproduces the published result, and how the
forecasters do on the real questions, with the data and the earnings history dated before each close.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from charrua_forecaster.pulse import backtest, forecaster, gaap, models, scoring
from charrua_forecaster.pulse.data import FolderData, Surprise, load_panel
from charrua_forecaster.pulse.spec import SPREAD, parse_spec
from charrua_forecaster.questions import NUMERIC, Question, parse_time

EPS_MONTHS = {
    m: i
    for i, m in enumerate(
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        1,
    )
}  # noqa: E501


def load_published(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def _question(row: dict) -> Question:
    return Question(
        post_id=row["post_id"],
        question_id=row["question_id"],
        type=NUMERIC,
        title=row["title"],
        url=row["source_url"],
        unit=row["question_unit"] or "",
        lower=row["range_min"],
        upper=row["range_max"],
        open_lower=True,
        open_upper=True,
        cdf_size=int(row["inbound_outcome_count"]) + 1,
        close_time=parse_time(row["close_time"]),
    )


def _outcome(row: dict) -> float:
    """The published value; a result printed with < or > lies beyond that end of the range."""
    if row["bound"] == "below":
        return row["range_min"] - 1e-6
    if row["bound"] == "above":
        return row["range_max"] + 1e-6
    return row["value"]


def _row(label: str, question: Question, cdf: list[float], outcome: float) -> dict:
    return {
        "forecaster": label,
        "log": scoring.log_score(cdf, question, outcome),
        "crps": scoring.crps(cdf, question, outcome),
    }


def _wide(centre: float, question: Question) -> list[float]:
    return scoring.to_cdf(scoring.normal_predictive(centre, (question.upper - question.lower) / 6.0), question)


def score_spreads(rows: list[dict], data: FolderData) -> list[dict]:
    """The published spread results: the rebuilt value against the published one, and the forecasts."""
    out = []
    for row in rows:
        question = _question(row)
        spec = parse_spec(question)
        if spec is None or spec.kind != SPREAD:
            continue
        cutoff = forecaster.data_cutoff(question.close_time)
        model = forecaster.predict(spec, data, cutoff)
        normal = forecaster.predict(spec, data, cutoff, normal=True)
        outcome = row["value"]
        dates, price_a, price_b = forecaster._aligned(data.bars(spec.assets[0]), data.bars(spec.assets[1]), spec.end)  # noqa: SLF001
        i0 = int(np.searchsorted(dates, np.datetime64(spec.start), side="left")) - 1
        rebuilt = 100.0 * (price_a[-1] / price_a[i0] - price_b[-1] / price_b[i0])
        out.append(
            {
                "label": row["label"] + " " + row["title"].split("(")[-1].rstrip(")"),
                "published": outcome,
                "rebuilt": round(float(rebuilt), 3),
                "scores": [
                    _row("model", question, scoring.to_cdf(model.predictive, question), outcome),
                    _row("calibrated normal", question, scoring.to_cdf(normal.predictive, question), outcome),
                    _row("wide normal", question, _wide(0.0, question), outcome),
                ],
            }
        )
    return out


def _report_row(panel: dict[str, list[Surprise]], company: str, boundary: date) -> Surprise | None:
    later = [s for s in panel.get(company, []) if boundary < s.reported <= boundary + timedelta(days=100)]
    return min(later, key=lambda s: s.reported) if later else None


def score_eps(rows: list[dict], panel: dict[str, list[Surprise]]) -> list[dict]:
    """Published EPS results, all on the GAAP basis, from the adjusted consensus and the panel before each report."""
    import re

    out = []
    for row in rows:
        if row["kind"] != "eps" or not row["company"]:
            continue
        match = re.search(r"after (\w+) (\d{4})", row["group"])
        month, year = EPS_MONTHS[match[1]], int(match[2])
        boundary = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
        report = _report_row(panel, row["company"], boundary)
        if report is None or report.consensus <= 0:
            continue
        question = _question(row)
        outcome = _outcome(row)
        cons, before = report.consensus, report.reported
        own = gaap.own_surprises(panel[row["company"]], before)[-gaap.OWN_QUARTERS :]
        errors = gaap.pooled_errors(panel, before, row["company"])
        raw = gaap.pooled_raw(panel, before, row["company"])
        adjusted_pool = [
            s.relative for sym, rs in panel.items() if sym != row["company"] for s in rs if s.reported < before
        ]
        if len(errors if own else raw) < backtest.MIN_OWN_POOL or len(adjusted_pool) < backtest.MIN_OWN_POOL:
            continue
        scores = [
            _row("GAAP model", question, scoring.to_cdf(models.gaap_model(cons, own, errors, raw), question), outcome),
            _row(
                "adjusted model used raw",
                question,
                scoring.to_cdf(models.surprise_model(cons, adjusted_pool, []), question),
                outcome,
            ),
            _row(
                "calibrated normal",
                question,
                scoring.to_cdf(models.surprise_normal(cons, raw or errors), question),
                outcome,
            ),
            _row("wide normal", question, _wide(cons, question), outcome),
        ]
        out.append(
            {
                "label": f"{row['edition'][-4:]} {row['company']}",
                "published": row["result_text"],
                "consensus": cons,
                "scores": scores,
            }
        )
    return out


def summarize(cases: list[dict]) -> dict:
    names = [s["forecaster"] for s in cases[0]["scores"]] if cases else []
    return {
        "cases": len(cases),
        "by_forecaster": {
            name: {
                "log_score": round(
                    float(np.mean([next(s for s in c["scores"] if s["forecaster"] == name)["log"] for c in cases])), 3
                ),
                "crps": round(
                    float(np.mean([next(s for s in c["scores"] if s["forecaster"] == name)["crps"] for c in cases])), 4
                ),
            }
            for name in names
        },
    }


def run(published: Path, data_dir: Path) -> dict:
    rows = load_published(published)
    data = FolderData(data_dir)
    panel = load_panel(data_dir / "eps_surprises.json")
    spreads = score_spreads(rows, data)
    eps = score_eps(rows, panel)
    return {
        "spreads": {"cases": spreads, "summary": summarize(spreads)},
        "eps": {"cases": eps, "summary": summarize(eps)},
        "max_spread_reproduction_error": max((abs(c["published"] - c["rebuilt"]) for c in spreads), default=math.nan),
    }
