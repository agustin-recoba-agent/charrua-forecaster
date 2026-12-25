"""Scores for a CDF on a question grid: log score against a uniform baseline, CRPS and interval coverage."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np

from charrua_forecaster import numeric
from charrua_forecaster.pulse.models import Predictive
from charrua_forecaster.questions import NUMERIC, Question

OPEN_END_BASELINE = 0.05  # mass a uniform reference puts beyond each open bound


def make_question(lower: float, upper: float, cdf_size: int = 201, unit: str = "", **kwargs) -> Question:
    """A numeric question with both bounds open, as every Market Pulse question has."""
    return Question(
        post_id=0,
        question_id=0,
        type=kwargs.pop("type", NUMERIC),
        title="",
        url="",
        lower=lower,
        upper=upper,
        open_lower=True,
        open_upper=True,
        cdf_size=cdf_size,
        unit=unit,
        open_time=datetime(2000, 1, 1, tzinfo=UTC),
        **kwargs,
    )


def grid_values(question: Question) -> np.ndarray:
    """Outcome values at the CDF's grid points."""
    position = np.linspace(0.0, 1.0, question.cdf_size)
    low, high, zero = float(question.lower), float(question.upper), question.zero_point
    if zero is None:
        return low + (high - low) * position
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio**position - 1) / (ratio - 1)


def to_cdf(predictive: Predictive, question: Question, floor: float = 0.0) -> list[float]:
    """The platform-legal CDF of a predictive distribution on the question's grid."""
    return numeric.legal(np.clip(predictive.cdf(grid_values(question)), 0.0, 1.0), question, floor)


def _bin(value: float, question: Question) -> int:
    bins = question.cdf_size - 1
    position = float(numeric.to_grid([value], question)[0])
    if position < 0:
        return 0
    if position > 1:
        return bins + 1
    return 1 + min(int(position * bins), bins - 1)


def log_score(cdf: list[float], question: Question, outcome: float) -> float:
    """ln(probability of the outcome's bin / a uniform reference); 0 is no better than uniform."""
    bins = question.cdf_size - 1
    index = _bin(outcome, question)
    mass = max(numeric.pmf(cdf)[index], 1e-12)
    if index in (0, bins + 1):
        return math.log(mass / OPEN_END_BASELINE)
    return math.log(mass * bins / (1.0 - 2 * OPEN_END_BASELINE))


def crps(cdf: list[float], question: Question, outcome: float) -> float:
    """Continuous ranked probability score over the grid, in the question's unit; outcomes clip to the range."""
    xs = grid_values(question)
    steps = np.diff(xs)
    heights = np.asarray(cdf)
    clipped = float(np.clip(outcome, xs[0], xs[-1]))
    indicator = (xs >= clipped).astype(float)
    squared = (heights - indicator) ** 2
    return float(np.sum(0.5 * (squared[1:] + squared[:-1]) * steps))


def covers(cdf: list[float], question: Question, outcome: float, level: float) -> bool:
    """Whether the outcome lies in the central `level` interval (e.g. 0.5 for the 25% to 75% quantiles)."""
    low = numeric.quantile(cdf, (1 - level) / 2, question)
    high = numeric.quantile(cdf, 1 - (1 - level) / 2, question)
    return low <= outcome <= high


def normal_predictive(centre: float, sd: float) -> Predictive:
    from scipy.special import ndtr

    return Predictive(lambda x: ndtr((np.asarray(x, dtype=float) - centre) / sd), {"sd": sd})


Scorer = Callable[[list[float], Question, float], float]
