"""Combining member forecasts: a plain mean, a pull toward 50% on binary questions, then clamps."""

from __future__ import annotations

import numpy as np


def binary(values: list[float], clamp: tuple[float, float], shrink: float = 1.0) -> float:
    """The mean, pulled toward 50% by `shrink` (1 keeps it, 0 gives 50%), then clamped."""
    return float(np.clip(shrink * np.mean(values) + (1.0 - shrink) * 0.5, *clamp))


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
