"""Test doubles for the Market Pulse modules: synthetic price paths and a data provider that serves them."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

from charrua_forecaster.pulse.calendar import is_trading_day
from charrua_forecaster.pulse.data import Bars, Consensus, Surprise, make_bars
from charrua_forecaster.questions import Question


def trading_dates(last: date, count: int) -> list[date]:
    days, day = [], last
    while len(days) < count:
        if is_trading_day(day):
            days.append(day)
        day -= timedelta(days=1)
    return days[::-1]


def walk(last: date, count: int, daily_vol: float, seed: int, start: float = 100.0, drift: float = 0.0) -> Bars:
    """A geometric random walk on trading days ending at `last`, with a flat intraday high 1% above the close."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, daily_vol, count - 1)
    close = start * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))
    return make_bars(trading_dates(last, count), close, close * 1.01)


class FakeData:
    """A DataProvider over fixed bars, one consensus row and fixed surprise histories."""

    def __init__(self, bars: dict[str, Bars], consensus: Consensus | None = None, history=None) -> None:
        self._bars = bars
        self._consensus = consensus
        self._history = history or {}

    def bars(self, key: str) -> Bars:
        return self._bars[key]

    def consensus(self, symbol: str) -> Consensus | None:
        return self._consensus

    def eps_history(self, symbol: str) -> list[Surprise]:
        return self._history.get(symbol, [])


def surprise_panel(count: int = 40, seed: int = 3, gaap_gap: float | None = None) -> dict[str, list[Surprise]]:
    """Companies with four quarters each, beating the consensus by about 4% give or take 5%.

    With `gaap_gap`, every quarter also carries a GAAP figure that many percent off the adjusted consensus.
    """
    rng = np.random.default_rng(seed)
    panel = {}
    for i in range(count):
        rows = []
        for q in range(4):
            consensus = 1.0 + 0.1 * i
            gaap = None if gaap_gap is None else consensus * (1 + gaap_gap + rng.normal(0, 0.02))
            actual = consensus * (1 + rng.normal(0.04, 0.05))
            reported = date(2026, 2, 1) + timedelta(days=91 * q)
            rows.append(Surprise(reported, actual, consensus, reported.strftime("%Y-%m"), gaap))
        panel[f"S{i}"] = rows
    return panel


def pulse_question(title: str, label: str, close: datetime, unit: str = "pp", lower=-5.0, upper=5.0, **kw) -> Question:
    from charrua_forecaster.questions import NUMERIC

    base = dict(
        post_id=1,
        question_id=7,
        type=NUMERIC,
        title=f"{title} ({label})",
        url="https://www.metaculus.com/questions/1/",
        unit=unit,
        lower=lower,
        upper=upper,
        open_lower=True,
        open_upper=True,
        close_time=close,
        open_time=None if close is None else close - timedelta(days=7),
        tournament="market-pulse-26q4",
    )
    base.update(kw)
    return Question(**base)


CLOSE = datetime(2026, 11, 9, 4, tzinfo=UTC)
SPREAD_TITLE = (
    "How much will Nasdaq-100 Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026?"
)
