from datetime import UTC, date, datetime

import numpy as np
import pytest

from charrua_forecaster import backtest, calibration
from charrua_forecaster.llm import CachingModel

from .fakes import Response, ScriptedModel, Session, question


def row(forecast, resolution, members=None, base_rate=None, market=None, title="t"):
    return {
        "title": title,
        "resolution": resolution,
        "forecast": forecast,
        "members": members or [forecast],
        "base_rate": base_rate,
        "market": market,
    }


def test_median_and_shrinkage():
    r = row(0.9, "no", members=[0.1, 0.2, 0.9], base_rate=0.2)
    assert calibration.median(r) == pytest.approx(0.2)
    assert calibration.shrink_to_half(r, 0.5) == pytest.approx(0.7)
    assert calibration.shrink_to_base_rate(r, 0.5) == pytest.approx(0.55)
    assert calibration.shrink_to_base_rate(row(0.9, "no"), 0.5) == pytest.approx(0.7)


def test_market_anchor_needs_a_market():
    assert calibration.market_anchor(row(0.9, "no", market=0.1), 0.5) == pytest.approx(0.5)
    assert calibration.market_anchor(row(0.9, "no"), 0.5) == 0.9


def test_fit_weight_prefers_full_shrinkage_on_overconfident_forecasts_and_ties_go_to_no_change():
    wrong = [row(0.9, "no"), row(0.1, "yes")]
    assert calibration.fit_weight(wrong, calibration.shrink_to_half) == 0.0
    right = [row(0.9, "yes"), row(0.1, "no")]
    assert calibration.fit_weight(right, calibration.shrink_to_half) == 1.0


def test_evaluate_scores_each_candidate_on_the_holdout_only():
    tuning = [row(0.9, "no", title=f"a{i}") for i in range(10)]
    holdout = [row(0.9, "no", title=f"b{i}") for i in range(10)]
    report = calibration.evaluate(tuning, holdout)
    shrunk = report["candidates"]["shrink to 50%"]
    assert shrunk["weight"] == 0.0
    assert shrunk["holdout_brier"] == pytest.approx(0.25)
    assert report["candidates"]["present bot"]["holdout_brier"] == pytest.approx(0.81)
    assert shrunk["vs_present"]["high"] < 0 and shrunk["vs_coin"]["mean"] == pytest.approx(0.0)
    assert report["n_holdout"] == 10


def test_paired_difference_interval_contains_the_mean():
    y = np.array([1.0, 0.0] * 20)
    diff = calibration.paired_difference(np.full(40, 0.6), np.full(40, 0.5), y)
    assert diff["low"] <= diff["mean"] <= diff["high"]


def test_caching_model_asks_once(tmp_path):
    inner = ScriptedModel("m", ["Probability: 40%"])
    cached = CachingModel(inner, tmp_path / "a.jsonl")
    first = cached.complete("prompt", 0.3)
    again = cached.complete("prompt", 0.3)
    other = cached.complete("prompt", 0.7)
    assert first.text == again.text == other.text
    assert len(inner.calls) == 2 and cached.hits == 1
    # A new process reads the file and makes no request at all.
    reloaded = CachingModel(ScriptedModel("m", ["x"]), tmp_path / "a.jsonl")
    assert reloaded.complete("prompt", 0.3).text == "Probability: 40%"
    assert reloaded.misses == 0


def test_split_by_date_puts_the_latest_closes_in_the_holdout():
    days = [5, 1, 4, 2, 3, 6]
    questions = [question(question_id=d, close_time=datetime(2026, 12, d, tzinfo=UTC)) for d in days]
    tuning, holdout = backtest.split_by_date(questions, 0.5)
    assert [q.question_id for q in tuning] == [1, 2, 3]
    assert [q.question_id for q in holdout] == [4, 5, 6]


def test_manifold_dataset_drops_personal_and_repeated_markets_and_reads_the_market_price():
    def market(i, title, **kw):
        base = {
            "id": f"m{i}",
            "question": title,
            "url": f"https://manifold.markets/x/q{i}",
            "resolution": "YES",
            "uniqueBettorCount": 30,
            "createdTime": 1_790_000_000_000,
            "closeTime": 1_790_000_000_000 + 10 * 86_400_000,
        }
        return {**base, **kw}

    page = [
        market(1, "Will the central bank cut rates in January?"),
        market(2, "Will I finish my book by March?"),
        market(3, "Will the central bank cut rates in March?"),
        market(4, "Will the central bank cut rates in May?"),
        market(5, "Will it snow?", closeTime=1_790_000_000_000 + 86_400_000),
    ]

    def answer(method, url, kw):
        if url.endswith("/search-markets"):
            return Response(body=page if kw["params"]["offset"] == 0 and kw["params"]["sort"] == "newest" else [])
        if url.endswith("/bets"):
            return Response(body=[{"probAfter": 0.42}])
        return Response(body={"textDescription": "details"})

    found = backtest.manifold_dataset(Session(answer), date(2026, 6, 1))
    assert [q.title for q in found] == [
        "Will the central bank cut rates in January?",
        "Will the central bank cut rates in March?",
    ]
    first = found[0]
    assert first.market_prob == 0.42
    assert first.as_of == datetime.fromtimestamp((1_790_000_000_000 + 0.2 * 10 * 86_400_000) / 1000, UTC)
