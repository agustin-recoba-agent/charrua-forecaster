"""Predictive distributions from price history: volatility-scaled empirical shapes, no model call.

Each forecaster takes only observations dated before the forecast and returns a `Predictive`: a
CDF over the quantity the question asks for. A move over H trading days is divided by the volatility
known on its first day, so the sample of standardized moves reaches back many years without mixing calm
and stormy markets. The forecast then rescales that sample by today's volatility.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtr

LONG_WINDOW = 504  # trading days in the slow variance
WARMUP = 260  # first days left out of the sample while the volatility estimate settles
MIN_SAMPLE = 400


class ModelError(RuntimeError):
    """The history is too short or too broken to forecast from."""


@dataclass(frozen=True)
class Params:
    lam: float = 0.94  # EWMA decay of the fast variance
    blend: float = 0.5  # weight of the fast variance; the rest is the two-year variance
    widen: float = 1.0  # multiplies every spread, for the few-sample and model-error margin
    tail_mix: float = 0.02  # share of a Student-t(3) mixed into the sample so an unseen move never scores badly
    lookback: int = 5000  # most recent windows used for the shape


DEFAULT = Params()


@dataclass(frozen=True)
class Predictive:
    """`cdf(x)` is P(outcome <= x) for an array of outcomes; `info` is what the comment reports."""

    cdf: Callable[[np.ndarray], np.ndarray]
    info: dict = field(default_factory=dict)


class Shape:
    """A smoothed empirical CDF of standardized moves, mixed with a heavy-tailed Student-t."""

    def __init__(self, z: Sequence[float], tail_mix: float = 0.02) -> None:
        z = np.sort(np.asarray(z, dtype=float))
        if len(z) < 30:
            raise ModelError(f"only {len(z)} standardized moves")
        spread = min(float(z.std()), float(np.subtract(*np.percentile(z, [75, 25]))) / 1.349)
        self.z = z
        self.bandwidth = max(0.9 * spread * len(z) ** -0.2, 1e-3)
        self.tail_mix = tail_mix

    def cdf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        smooth = np.zeros_like(u)
        for chunk in np.array_split(np.arange(u.size), max(1, u.size // 64)):
            smooth.flat[chunk] = ndtr((u.flat[chunk][:, None] - self.z[None, :]) / self.bandwidth).mean(axis=1)
        from scipy.stats import t as student  # late import: scipy.stats is slow to load

        return (1.0 - self.tail_mix) * smooth + self.tail_mix * student.cdf(u, df=3)

    def quantile(self, level: float) -> float:
        return float(np.quantile(self.z, level))


def volatility(changes: np.ndarray, lam: float, blend: float) -> np.ndarray:
    """Daily volatility known after each change: a blend of an EWMA variance and the two-year mean square."""
    square = np.asarray(changes, dtype=float) ** 2
    seed = float(square[:WARMUP].mean()) if square.size > WARMUP else float(square.mean())
    fast = lfilter([1.0 - lam], [1.0, -lam], square, zi=[lam * seed])[0]
    running = np.concatenate([[0.0], np.cumsum(square)])
    index = np.arange(1, square.size + 1)
    window = np.minimum(index, LONG_WINDOW)
    slow = (running[index] - running[index - window]) / window
    return np.sqrt(np.maximum(blend * fast + (1.0 - blend) * slow, 1e-12))


def _standardize(target: np.ndarray, sigma: np.ndarray, horizon: int, params: Params) -> np.ndarray:
    """z = move over `horizon` days / (volatility on its first day * sqrt(horizon)); broken windows dropped."""
    z = target / (sigma * math.sqrt(horizon))
    z = z[WARMUP:]
    z = z[np.isfinite(z)][-params.lookback :]
    if len(z) < MIN_SAMPLE:
        raise ModelError(f"only {len(z)} usable windows for a {horizon}-day move")
    return z


def spread_model(
    price_a: np.ndarray, price_b: np.ndarray, horizon: int, params: Params = DEFAULT, shift: float = 0.0
) -> Predictive:
    """P(100 * (A's return - B's return) <= x) over `horizon` trading days after the last price.

    `shift` is the part of the spread already realized when the period has started.
    """
    a, b = np.asarray(price_a, dtype=float), np.asarray(price_b, dtype=float)
    if len(a) != len(b) or len(a) < WARMUP + horizon + MIN_SAMPLE:
        raise ModelError("price histories are too short or not aligned")
    with np.errstate(divide="ignore", invalid="ignore"):
        daily = 100.0 * (a[1:] / a[:-1] - b[1:] / b[:-1])
        sigma = volatility(np.nan_to_num(daily), params.lam, params.blend)  # sigma[t-1]: known at day t
        starts = np.arange(1, len(a) - horizon)  # first day t of each complete window
        target = 100.0 * (a[starts + horizon] / a[starts] - b[starts + horizon] / b[starts])
    z = _standardize(target, sigma[starts - 1], horizon, params)
    scale = float(sigma[-1]) * math.sqrt(horizon) * params.widen
    shape = Shape(z, params.tail_mix)
    return Predictive(
        lambda x: shape.cdf((np.asarray(x, dtype=float) - shift) / scale),
        {"scale": scale, "windows": len(z), "horizon": horizon, "daily_vol": float(sigma[-1])},
    )


def level_model(values: np.ndarray, horizon: int, params: Params = DEFAULT, log: bool = False) -> Predictive:
    """P(level after `horizon` trading days <= x). Changes are in logs for a spread that scales with its level."""
    level = np.asarray(values, dtype=float)
    if len(level) < WARMUP + horizon + MIN_SAMPLE // 2:
        raise ModelError("history is too short")
    series = np.log(level) if log else level
    daily = np.diff(series)
    sigma = volatility(daily, params.lam, params.blend)
    starts = np.arange(1, len(series) - horizon)
    target = series[starts + horizon] - series[starts]
    warm = min(WARMUP, len(starts) // 3)
    z = target / (sigma[starts - 1] * math.sqrt(horizon))
    z = z[warm:]
    z = z[np.isfinite(z)][-params.lookback :]
    if len(z) < MIN_SAMPLE // 2:
        raise ModelError(f"only {len(z)} usable windows for a {horizon}-day change")
    scale = float(sigma[-1]) * math.sqrt(horizon) * params.widen
    shape = Shape(z, params.tail_mix)
    last = float(series[-1])

    def cdf(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if log:
            with np.errstate(divide="ignore"):
                moved = np.log(np.maximum(x, 1e-12))
        else:
            moved = x
        return shape.cdf((moved - last) / scale)

    return Predictive(cdf, {"scale": scale, "windows": len(z), "horizon": horizon, "daily_vol": float(sigma[-1])})


def vix_max_model(
    close: np.ndarray, high: np.ndarray, gap: int, days: int, params: Params = DEFAULT, floor: float = 0.0
) -> Predictive:
    """P(max intraday VIX over `days` trading days that start `gap` days after the last close <= x).

    ln(max high) is regressed on ln(last close) over every past window of the same shape; the residuals are
    scaled by a fitted function of the level and their sample gives the shape. `floor` is a maximum already
    seen in the part of the period that has passed.
    """
    close, high = np.asarray(close, dtype=float), np.asarray(high, dtype=float)
    n = len(close)
    if n < days + gap + MIN_SAMPLE:
        raise ModelError("VIX history is too short")
    window_max = np.lib.stride_tricks.sliding_window_view(high, days).max(axis=1)  # window starting at i
    starts = np.arange(0, n - gap - days)
    y = np.log(window_max[starts + gap + 1])
    x = np.log(close[starts])
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep][-params.lookback :], y[keep][-params.lookback :]
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    spread_slope, spread_intercept = np.polyfit(x, np.abs(residual), 1)

    def scale_at(level: float) -> float:
        return max(spread_intercept + spread_slope * level, 0.25 * float(np.abs(residual).mean()))

    z = residual / np.array([scale_at(v) for v in x])
    x0 = math.log(float(close[-1]))
    centre, scale = intercept + slope * x0, scale_at(x0) * params.widen
    shape = Shape(z, params.tail_mix)
    # The lowest possible maximum is the last close or the floor: the intraday high is never below the close.

    def cdf(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        with np.errstate(divide="ignore"):
            out = shape.cdf((np.log(np.maximum(v, 1e-12)) - centre) / scale)
        return np.where(v < floor, 0.0, out)

    return Predictive(
        cdf,
        {"median": math.exp(centre + scale * shape.quantile(0.5)), "windows": len(z), "gap": gap, "days": days},
    )


def surprise_model(
    consensus: float,
    pool: Sequence[float],
    own: Sequence[float],
    params: Params = DEFAULT,
    pool_weight: float = 4.0,
) -> Predictive:
    """P(reported EPS <= x) from the consensus and relative surprises (actual - consensus) / |consensus|.

    `pool` holds the surprises of many large companies; `own` the company's. The company's average
    surprise counts for as many quarters as it has, against `pool_weight` quarters of the pooled average.
    The shape is the pool's.
    """
    pool = np.asarray(pool, dtype=float)
    if consensus <= 0 or len(pool) < 30:
        raise ModelError("needs a positive consensus and a pooled sample")
    own = np.asarray(own, dtype=float)
    pooled_centre = float(np.median(pool))
    weight = len(own) / (len(own) + pool_weight)
    centre = weight * float(own.mean()) + (1.0 - weight) * pooled_centre if len(own) else pooled_centre
    z = (pool - pooled_centre) * params.widen + centre
    shape = Shape(z, params.tail_mix)

    def cdf(x: np.ndarray) -> np.ndarray:
        return shape.cdf(np.asarray(x, dtype=float) / consensus - 1.0)

    return Predictive(cdf, {"centre": centre, "windows": len(z), "own_quarters": len(own)})


def gaap_model(
    consensus: float,
    own: Sequence[float],
    errors: Sequence[float],
    raw: Sequence[float],
    params: Params = DEFAULT,
) -> Predictive:
    """P(reported GAAP EPS <= x) from an adjusted consensus, for a question that resolves on GAAP.

    An adjusted consensus is never used raw for a GAAP question. Each `own` value is the company's recent
    (GAAP EPS - adjusted consensus) / |consensus|, so their mean is the recent gap. The centre is the
    consensus moved by that gap, and the spread is the pool's past errors of exactly that rule
    (a quarter's GAAP surprise less the mean of the same company's earlier quarters), which are wider than the
    adjusted surprises because the gap itself moves. A company with no GAAP history gets the pooled raw
    GAAP surprises, shifted to their median, which are wider still.
    """
    if consensus <= 0:
        raise ModelError("needs a positive consensus")
    own = np.asarray(own, dtype=float)[-4:]
    if len(own):
        sample, centre = np.asarray(errors, dtype=float), float(own.mean())
        z = sample * params.widen + centre
    else:
        sample = np.asarray(raw, dtype=float)
        centre = float(np.median(sample)) if len(sample) else 0.0
        z = (sample - centre) * params.widen + centre
    if len(sample) < 30:
        raise ModelError(f"only {len(sample)} past GAAP surprises")
    shape = Shape(z, params.tail_mix)

    def cdf(x: np.ndarray) -> np.ndarray:
        return shape.cdf(np.asarray(x, dtype=float) / consensus - 1.0)

    return Predictive(cdf, {"centre": centre, "windows": len(z), "own_quarters": len(own)})


def _normal(centre: float, sd: float, info: dict) -> Predictive:
    sd = max(float(sd), 1e-9)
    return Predictive(lambda x: ndtr((np.asarray(x, dtype=float) - centre) / sd), {"sd": sd, **info})


def spread_normal(price_a: np.ndarray, price_b: np.ndarray, horizon: int, shift: float = 0.0, lookback: int = 2500):
    """The calibrated normal for a spread: zero (plus what is realized) and the root mean square of past moves."""
    a, b = np.asarray(price_a, dtype=float), np.asarray(price_b, dtype=float)
    starts = np.arange(max(1, len(a) - horizon - lookback), len(a) - horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        moves = 100.0 * (a[starts + horizon] / a[starts] - b[starts + horizon] / b[starts])
    moves = moves[np.isfinite(moves)]
    if len(moves) < MIN_SAMPLE:
        raise ModelError("price histories are too short")
    return _normal(shift, float(np.sqrt(np.mean(moves**2))), {"windows": len(moves), "horizon": horizon})


def level_normal(values: np.ndarray, horizon: int, log: bool = False, lookback: int = 2500) -> Predictive:
    """The calibrated normal for a level: the last value and the root mean square of past changes over the horizon."""
    level = np.log(np.asarray(values, dtype=float)) if log else np.asarray(values, dtype=float)
    moves = (level[horizon:] - level[:-horizon])[-lookback:]
    if len(moves) < MIN_SAMPLE // 2:
        raise ModelError("history is too short")
    last = float(level[-1])
    sd = float(np.sqrt(np.mean(moves**2)))

    def cdf(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        moved = np.log(np.maximum(x, 1e-12)) if log else x
        return ndtr((moved - last) / sd)

    return Predictive(cdf, {"sd": sd, "windows": len(moves), "horizon": horizon})


def vix_normal(close: np.ndarray, high: np.ndarray, gap: int, days: int, floor: float = 0.0) -> Predictive:
    """The calibrated normal for the VIX maximum: the last close and the root mean square of past misses."""
    close, high = np.asarray(close, dtype=float), np.asarray(high, dtype=float)
    if len(close) < days + gap + MIN_SAMPLE:
        raise ModelError("VIX history is too short")
    window_max = np.lib.stride_tricks.sliding_window_view(high, days).max(axis=1)
    starts = np.arange(0, len(close) - gap - days)
    misses = (window_max[starts + gap + 1] - close[starts])[-2500:]
    base = _normal(float(close[-1]), float(np.sqrt(np.mean(misses**2))), {"windows": len(misses)})
    return Predictive(lambda v: np.where(np.asarray(v) < floor, 0.0, base.cdf(v)), base.info)


def surprise_normal(consensus: float, relative: Sequence[float]) -> Predictive:
    """The calibrated normal for EPS: the consensus and the root mean square of past relative misses times it."""
    relative = np.asarray(relative, dtype=float)
    if consensus <= 0 or len(relative) < 30:
        raise ModelError("needs a positive consensus and a pooled sample")
    return _normal(consensus, consensus * float(np.sqrt(np.mean(relative**2))), {"windows": len(relative)})


def on_grid(predictive: Predictive, positions: np.ndarray) -> np.ndarray:
    """The CDF at outcome values; kept in one place so the backtest scores exactly what is posted."""
    return np.clip(predictive.cdf(positions), 0.0, 1.0)
