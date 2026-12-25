"""Market Pulse questions answered from price and earnings data, with no model call for the number."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import numpy as np

from charrua_forecaster import numeric
from charrua_forecaster.config import PULSE_KINDS
from charrua_forecaster.pipeline import Forecast, payload
from charrua_forecaster.pulse import gaap, models, scoring
from charrua_forecaster.pulse.calendar import trading_days_between
from charrua_forecaster.pulse.data import Bars, DataProvider, Surprise, load_panel
from charrua_forecaster.pulse.models import Params, Predictive
from charrua_forecaster.pulse.spec import EPS, EPS_BASIS_PROVEN, LEVEL, SPREAD, VIX_MAX, Spec, parse_spec
from charrua_forecaster.questions import BINARY, Question

log = logging.getLogger(__name__)

BINARY_CLAMP = (0.02, 0.98)
STALE_AFTER = timedelta(days=6)  # a series whose last bar is older than this is stuck, not just waiting for a weekend
EPS_QUARTER_SLACK = timedelta(days=35)  # a quarter ending this long before the boundary was reported already
SOURCE_NAMES = {
    "ES": "Yahoo S&P 500 futures (ES=F)",
    "NQ": "Yahoo Nasdaq-100 futures (NQ=F)",
    "CL": "Yahoo crude oil futures (CL=F)",
    "GC": "Yahoo gold futures (GC=F)",
    "NVDA": "Yahoo NVDA",
    "MSFT": "Yahoo MSFT",
    "AAPL": "Yahoo AAPL",
    "VIX": "Cboe VIX history",
    "UST10Y": "FRED DGS10",
    "HYOAS": "FRED BAMLH0A0HYM2",
}


@dataclass(frozen=True)
class Prediction:
    predictive: Predictive
    data_through: date | None  # last observation used; None when the data has no date (consensus only)
    sources: tuple[str, ...]
    method: str
    info: dict = field(default_factory=dict)


@dataclass
class PulseForecast(Forecast):
    data_through: date | None = None


def data_cutoff(now: datetime) -> date:
    """The last date whose daily bar is complete: today's only once the US futures day has ended."""
    now = now.astimezone(UTC)
    return now.date() if now.hour >= 23 else now.date() - timedelta(days=1)


def _fresh(last: date, cutoff: date) -> bool:
    return cutoff - last <= STALE_AFTER


def _aligned(first: Bars, second: Bars, cutoff: date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first, second = first.until(cutoff), second.until(cutoff)
    common, left, right = np.intersect1d(first.dates, second.dates, return_indices=True)
    return common, first.close[left], second.close[right]


def predict(
    spec: Spec,
    data: DataProvider,
    cutoff: date,
    params: Params = models.DEFAULT,
    panel: dict[str, list[Surprise]] | None = None,
    normal: bool = False,
) -> Prediction | None:
    """The predictive distribution for one parsed question, or `None` when this data cannot answer it.

    With `normal`, the calibrated normal of the same quantity instead of the fitted model.
    """
    if spec.kind == SPREAD:
        return _spread(spec, data, cutoff, params, normal)
    if spec.kind == VIX_MAX:
        return _vix(spec, data, cutoff, params, normal)
    if spec.kind == LEVEL:
        return _level(spec, data, cutoff, params, normal)
    if spec.kind == EPS:
        return _eps(spec, data, cutoff, params, panel, normal)
    return None


def _spread(spec: Spec, data: DataProvider, cutoff: date, params: Params, normal: bool) -> Prediction | None:
    a, b = spec.assets  # type: ignore[misc]
    dates, price_a, price_b = _aligned(data.bars(a), data.bars(b), cutoff)
    if len(dates) == 0:
        return None
    last = dates[-1].astype("datetime64[D]").item()
    if not _fresh(last, cutoff):
        return None
    before = int(np.searchsorted(dates, np.datetime64(spec.start), side="left")) - 1  # last close before the period
    if last < spec.end and last >= spec.start:  # the period has begun: its realized part is known
        base = price_a[before], price_b[before]
        shift = 100.0 * (price_a[-1] / base[0] - price_b[-1] / base[1])
        horizon = trading_days_between(last, spec.end)
    else:
        shift, horizon = 0.0, trading_days_between(spec.start - timedelta(days=1), spec.end)
    if horizon < 1 or last >= spec.end:
        return None
    if normal:
        predictive = models.spread_normal(price_a, price_b, horizon, shift)
        method = f"{horizon}-day spread, normal with the root mean square of {predictive.info['windows']} past moves"
    else:
        predictive = models.spread_model(price_a, price_b, horizon, params, shift)
        method = f"{horizon}-day spread, volatility-scaled history of {predictive.info['windows']} windows"
    sources = (SOURCE_NAMES[a], SOURCE_NAMES[b])
    return Prediction(predictive, last, sources, method, predictive.info)


def _vix(spec: Spec, data: DataProvider, cutoff: date, params: Params, normal: bool) -> Prediction | None:
    bars = data.bars("VIX").until(cutoff)
    if len(bars) == 0:
        return None
    last = bars.last_date
    if last >= spec.end or not _fresh(last, cutoff):
        return None
    started = last >= spec.start
    if started:  # part of the period is over: its highest high is the floor
        seen = bars.dates >= np.datetime64(spec.start)
        floor = float(bars.high[seen].max())
        days, gap = trading_days_between(last, spec.end), 0
    else:
        floor = 0.0
        days = trading_days_between(spec.start - timedelta(days=1), spec.end)
        gap = trading_days_between(last, spec.start - timedelta(days=1))
    if days < 1:
        return None
    if normal:
        predictive = models.vix_normal(bars.close, bars.high, gap, days, floor)
        method = f"{days}-day maximum, normal on the last close with the root mean square of past misses"
    else:
        predictive = models.vix_max_model(bars.close, bars.high, gap, days, params, floor)
        method = f"regression of the {days}-day maximum high on the last close, {predictive.info['windows']} windows"
    return Prediction(predictive, last, (SOURCE_NAMES["VIX"],), method, predictive.info)


def _level(spec: Spec, data: DataProvider, cutoff: date, params: Params, normal: bool) -> Prediction | None:
    bars = data.bars(spec.series).until(cutoff)
    if len(bars) == 0:
        return None
    last = bars.last_date
    horizon = trading_days_between(last, spec.end)
    if horizon < 1 or not _fresh(last, cutoff):
        return None
    log_scale = spec.series == "HYOAS"
    if normal:
        predictive = models.level_normal(bars.close, horizon, log_scale)
        method = f"{horizon}-day change, normal with the root mean square of past changes"
    else:
        predictive = models.level_model(bars.close, horizon, params, log=log_scale)
        method = f"{horizon}-day change, volatility-scaled history of {predictive.info['windows']} windows"
    return Prediction(predictive, last, (SOURCE_NAMES[spec.series],), method, predictive.info)


def eps_basis_for(spec: Spec) -> str:
    """The basis a question resolves on: its text if it names one, else what the published results prove."""
    return spec.eps_basis or EPS_BASIS_PROVEN.get(spec.company, "")


def _eps(
    spec: Spec,
    data: DataProvider,
    cutoff: date,
    params: Params,
    panel: dict[str, list[Surprise]] | None,
    normal: bool,
) -> Prediction | None:
    basis = eps_basis_for(spec)
    if not basis:
        return None  # no text and no published result for this company: the model pipeline answers
    consensus = data.consensus(spec.company)
    if consensus is None or consensus.quarter_end < spec.boundary - EPS_QUARTER_SLACK:
        return None  # not the quarter the question asks about
    panel = load_panel() if panel is None else panel
    history = [s for s in data.eps_history(spec.company) if s.reported <= cutoff]
    sources = ("Yahoo analyst consensus", "Nasdaq earnings surprises")
    if basis == "gaap":
        # The consensus is an adjusted figure: a GAAP question gets the consensus moved by the company's recent gap.
        own = gaap.own_surprises(history, cutoff)
        errors = gaap.pooled_errors(panel, cutoff, spec.company)
        raw = gaap.pooled_raw(panel, cutoff, spec.company)
        if normal:
            predictive = models.surprise_normal(
                consensus.eps_mean * (1.0 + (sum(own[-4:]) / len(own[-4:]) if own else 0.0)), raw or errors
            )
        else:
            predictive = models.gaap_model(consensus.eps_mean, own, errors, raw, params)
        method = (
            f"GAAP EPS from the adjusted consensus {consensus.eps_mean:.2f} ({consensus.analysts or '?'} analysts), "
            f"moved by the recent gap of {len(own[-4:])} quarters and widened by {len(errors)} past gap errors"
        )
        return Prediction(predictive, None, (*sources, "SEC XBRL filings"), method, predictive.info)
    pool = [
        s.relative for symbol, rows in panel.items() if symbol != spec.company for s in rows if s.reported <= cutoff
    ]
    own_rel = [s.relative for s in history]
    if normal:
        predictive = models.surprise_normal(consensus.eps_mean, pool)
    else:
        predictive = models.surprise_model(consensus.eps_mean, pool, own_rel, params)
    method = (
        f"adjusted consensus {consensus.eps_mean:.2f} ({consensus.analysts or '?'} analysts) times the surprise "
        f"history of {len(pool)} quarters of large companies and {len(own_rel)} of its own"
    )
    return Prediction(predictive, None, sources, method, {**predictive.info, "consensus": consensus.eps_mean})


class PulseForecaster:
    """Turns a recognised Market Pulse question into a forecast; returns `None` for anything else."""

    def __init__(
        self,
        data: DataProvider,
        kinds: tuple[str, ...] = PULSE_KINDS,
        params: Params = models.DEFAULT,
        panel: dict[str, list[Surprise]] | None = None,
        uniform_floor: float = 0.0,
        normal_kinds: tuple[str, ...] = (),
    ) -> None:
        self.data = data
        self.kinds = kinds
        self.normal_kinds = normal_kinds
        self.params = params
        self.panel = panel
        self.uniform_floor = uniform_floor

    def recognises(self, question: Question) -> Spec | None:
        spec = parse_spec(question)
        return spec if spec and spec.key in self.kinds else None

    def forecast(self, question: Question, now: datetime) -> PulseForecast | None:
        spec = self.recognises(question)
        if spec is None:
            return None
        try:
            prediction = predict(
                spec, self.data, data_cutoff(now), self.params, self.panel, spec.key in self.normal_kinds
            )
        except (models.ModelError, OSError, RuntimeError, KeyError, ValueError) as error:
            log.warning("statistical forecast of %s failed (%s); the model pipeline takes over", question.url, error)
            return None
        if prediction is None:
            return None
        if question.type == BINARY:
            if spec.kind != SPREAD:
                return None
            value = float(np.clip(1.0 - prediction.predictive.cdf(np.array([0.0]))[0], *BINARY_CLAMP))
        else:
            try:
                value = scoring.to_cdf(prediction.predictive, question, self.uniform_floor)
            except numeric.CdfError as error:
                log.warning("CDF for %s is not valid (%s); the model pipeline takes over", question.url, error)
                return None
        comment = render_comment(question, value, prediction)
        return PulseForecast(question, value, payload(question, value), comment, data_through=prediction.data_through)


def render_comment(question: Question, value, prediction: Prediction) -> str:
    from charrua_forecaster.comment import summary

    through = f" Data through {prediction.data_through}." if prediction.data_through else ""
    lines = [
        f"**Forecast:** {summary(question, value)}",
        "",
        "Statistical forecast, no model run: " + prediction.method + ".",
        "Sources: " + "; ".join(prediction.sources) + "." + through,
    ]
    return "\n".join(lines)


ProviderFactory = Callable[[], DataProvider]
