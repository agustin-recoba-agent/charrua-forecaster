"""A neutral forecast for when no model run gives a usable answer and the question is about to close."""

from __future__ import annotations

import re

import numpy as np

from charrua_forecaster import numeric
from charrua_forecaster.questions import BINARY, MULTIPLE_CHOICE, Question

# Share of binary questions that resolve Yes on Metaculus is well under half; used only when the
# outside view gave no base rate either.
DEFAULT_BINARY_PRIOR = 0.35


def base_rate(outside_view: str) -> float | None:
    """The 'Base rate: NN%' line of the outside view, as a probability, or None."""
    matches = re.findall(r"base rate\W*?(\d+(?:\.\d+)?)\s*%", outside_view, flags=re.IGNORECASE)
    return float(matches[-1]) / 100.0 if matches else None


def prior(question: Question, outside_view: str, clamp: tuple[float, float], mc_floor: float) -> float | dict | list:
    """The outside view's base rate for a binary question, otherwise a flat spread over the options or range."""
    if question.type == BINARY:
        rate = base_rate(outside_view)
        return float(np.clip(DEFAULT_BINARY_PRIOR if rate is None else rate, *clamp))
    if question.type == MULTIPLE_CHOICE:
        share = 1.0 / len(question.options)
        return {option: max(share, mc_floor) for option in question.options}
    return numeric.legal(np.linspace(0.0, 1.0, question.cdf_size), question)
