"""Percentiles to the CDF the platform accepts for numeric, discrete and date questions.

The grid, the step limits and the bound rules follow the platform's validator as nostreambot
documents it (numeric/pchip_cdf.py, numeric/config.py and numeric/pmf_cdf.py upstream).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from scipy.interpolate import PchipInterpolator

from charrua_forecaster.questions import Question

OPEN_TAIL_MIN = 0.001
# Kept above the server minimum so rounding never lands a step under it.
STEP_MARGIN = 1.05


class CdfError(RuntimeError):
    pass


def step_limits(cdf_size: int) -> tuple[float, float]:
    """The server's (min, max) step between neighbouring CDF points, rounded as it rounds them."""
    inbound = max(1, cdf_size - 1)
    return round(0.01 / inbound, 9), min(1.0, math.floor(0.2 * 200.0 / inbound * 1e9) / 1e9)


def to_grid(values: Sequence[float], question: Question) -> np.ndarray:
    """Outcome values to grid position: 0 at the lower bound, 1 at the upper, log-spaced if the question is."""
    values = np.asarray(values, dtype=float)
    low, high, zero = float(question.lower), float(question.upper), question.zero_point
    if zero is None:
        return (values - low) / (high - low)
    ratio = (high - zero) / (low - zero)
    relative = np.maximum((values - zero) / (low - zero), 1e-12)
    return np.log(relative) / math.log(ratio)


def from_percentiles(percentiles: dict[float, float], question: Question, widen: float = 1.0) -> list[float]:
    """A valid CDF through the given percentiles (levels 0-100), with tails widened by `widen`."""
    levels = sorted(percentiles)
    probs = np.array(levels) / 100.0
    position = to_grid([percentiles[level] for level in levels], question)
    position = np.maximum.accumulate(position)
    position = position + np.arange(len(position)) * 1e-6  # strictly increasing for the interpolator
    middle = float(np.interp(0.5, probs, position))
    distance = np.abs(probs - 0.5) / max(np.abs(probs - 0.5).max(), 1e-9)
    position = middle + (position - middle) * (1.0 + (widen - 1.0) * distance)
    span = position[-1] - position[0]
    xs = np.concatenate([[position[0] - span], position, [position[-1] + span]])
    ys = np.concatenate([[0.0], probs, [1.0]])
    grid = np.linspace(0.0, 1.0, question.cdf_size)
    cdf = PchipInterpolator(xs, ys, extrapolate=False)(grid)
    cdf = np.where(np.isnan(cdf), np.where(grid < xs[0], 0.0, 1.0), cdf)
    return legal(cdf, question)


def legal(cdf: Sequence[float], question: Question, uniform: float = 0.0) -> list[float]:
    """Fit a monotone CDF to the bound rules and step limits, then check it.

    `uniform` is the least share of the forecast spread evenly over the bins.
    """
    cdf = np.clip(np.asarray(cdf, dtype=float), 0.0, 1.0)
    floor = cdf[0] if not question.open_lower else 0.0
    ceiling = cdf[-1] if not question.open_upper else 1.0
    if ceiling - floor < 1e-6:
        cdf = np.linspace(0.0, 1.0, len(cdf))  # all mass outside a closed range: fall back to flat
    else:
        cdf = (cdf - floor) / (ceiling - floor)
    low = OPEN_TAIL_MIN if question.open_lower else 0.0
    high = 1.0 - OPEN_TAIL_MIN if question.open_upper else 1.0
    cdf = np.clip(cdf, low, high)
    cdf[0], cdf[-1] = max(cdf[0], low), min(cdf[-1], high)
    if not question.open_lower:
        cdf[0] = 0.0
    if not question.open_upper:
        cdf[-1] = 1.0
    cdf = _blend_to_step_limits(cdf, low, high, uniform)
    check(cdf, question)
    return [float(value) for value in cdf]


def _blend_to_step_limits(cdf: np.ndarray, low: float, high: float, uniform: float = 0.0) -> np.ndarray:
    """Mix in the least of a straight ramp from `low` to `high` (at least `uniform`) that puts every step within limits.

    The ramp meets the bound rules, so any mix does too. Each step is linear in the mix weight, so
    each limit gives a lower bound on the weight and the answer is the largest of them.
    """
    min_step, max_step = step_limits(len(cdf))
    low_target, high_target = min_step * STEP_MARGIN, max_step * 0.999
    steps = np.diff(cdf)
    ramp = (high - low) / (len(cdf) - 1)
    weight = uniform
    short = steps < low_target
    if short.any():
        weight = max(weight, float(np.max((low_target - steps[short]) / (ramp - steps[short]))))
    tall = steps > high_target
    if tall.any():
        weight = max(weight, float(np.max((steps[tall] - high_target) / (steps[tall] - ramp))))
    if weight == 0.0:
        return cdf
    weight = min(1.0, weight * 1.001)
    return (1.0 - weight) * cdf + weight * np.linspace(low, high, len(cdf))


def check(cdf: Sequence[float], question: Question) -> None:
    """Raise CdfError where the platform would reject the CDF."""
    heights = np.asarray(cdf, dtype=float)
    if heights.size != question.cdf_size or np.isnan(heights).any():
        raise CdfError(f"CDF has {heights.size} points or NaN; the question takes {question.cdf_size}")
    steps = np.round(np.diff(np.round(heights, 10)), 9)
    min_step, max_step = step_limits(question.cdf_size)
    if steps.min() < min_step or steps.max() > max_step:
        raise CdfError(f"CDF step outside [{min_step}, {max_step}]: {steps.min()}..{steps.max()}")
    first, last = round(float(heights[0]), 10), round(float(heights[-1]), 10)
    if question.open_lower and first < OPEN_TAIL_MIN or not question.open_lower and first != 0.0:
        raise CdfError(f"cdf[0]={first} breaks the lower bound rule")
    if question.open_upper and last > 1 - OPEN_TAIL_MIN or not question.open_upper and last != 1.0:
        raise CdfError(f"cdf[-1]={last} breaks the upper bound rule")


def from_grid(position: float, question: Question) -> float:
    """Inverse of to_grid for one position."""
    low, high, zero = float(question.lower), float(question.upper), question.zero_point
    if zero is None:
        return low + (high - low) * position
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio**position - 1) / (ratio - 1)


def quantile(cdf: Sequence[float], level: float, question: Question) -> float:
    """The outcome value at which the CDF reaches `level`, clipped to the question range."""
    grid = np.linspace(0.0, 1.0, len(cdf))
    return from_grid(float(np.interp(level, np.asarray(cdf), grid)), question)


def outcome_bin(resolution: str, question: Question) -> int:
    """Index of the resolved outcome in the PMF [below, bin 1..n, above]."""
    bins = question.cdf_size - 1
    if resolution == "below_lower_bound":
        return 0
    if resolution == "above_upper_bound":
        return bins + 1
    value = _resolution_value(resolution, question)
    position = float(to_grid([value], question)[0])
    if position < 0:
        return 0
    if position > 1:
        return bins + 1
    return 1 + min(int(position * bins), bins - 1)


def pmf(cdf: Sequence[float]) -> list[float]:
    heights = list(cdf)
    return [heights[0], *np.diff(heights).tolist(), 1.0 - heights[-1]]


def _resolution_value(resolution: str, question: Question) -> float:
    try:
        return float(resolution)
    except ValueError:
        return datetime.fromisoformat(resolution.replace("Z", "+00:00")).timestamp()
