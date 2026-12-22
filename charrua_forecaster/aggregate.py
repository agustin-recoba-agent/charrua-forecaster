"""Combining member forecasts: a plain mean, then clamps. No extremizing."""

from __future__ import annotations

import numpy as np


def binary(values: list[float], clamp: tuple[float, float]) -> float:
    return float(np.clip(np.mean(values), *clamp))


def multiple_choice(members: list[dict[str, float]], floor: float) -> dict[str, float]:
    options = list(members[0])
    mean = np.array([np.mean([member[option] for member in members]) for option in options])
    mean = np.maximum(mean, floor)
    mean = mean / mean.sum()
    return dict(zip(options, (float(value) for value in mean), strict=True))


def continuous(cdfs: list[list[float]]) -> list[float]:
    return [float(value) for value in np.mean(np.asarray(cdfs, dtype=float), axis=0)]


def spread(values: list) -> float:
    """Largest gap between members: on the probability for binary, on any option for multiple choice."""
    if not values:
        return 0.0
    if isinstance(values[0], dict):
        return max(max(m[o] for m in values) - min(m[o] for m in values) for o in values[0])
    return max(values) - min(values)
