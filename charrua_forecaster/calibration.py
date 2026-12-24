"""Offline tests of simple changes to the binary forecast, scored on saved backtest rows.

Each candidate turns the saved member forecasts, the outside view's base rate and the market price into
a new probability, so no model request is needed. A parameter is fitted on the tuning rows only; the
holdout rows are scored once per candidate, against the present bot and against a constant 50%.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

CLAMP = (0.03, 0.97)
WEIGHTS = tuple(round(w * 0.1, 1) for w in range(11))
BOOTSTRAP_SAMPLES = 10_000


def load_rows(path: Path) -> list[dict]:
    """Scored binary rows that carry member forecasts."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("members") and r.get("complete", True)]


def outcome(row: dict) -> float:
    return 1.0 if row["resolution"] == "yes" else 0.0


def brier(probabilities: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return (probabilities - outcomes) ** 2


def clamp(value: float) -> float:
    return float(np.clip(value, *CLAMP))


def present(row: dict, _w: float = 1.0) -> float:
    return row["forecast"]


def coin(_row: dict, _w: float = 1.0) -> float:
    return 0.5


def median(row: dict, _w: float = 1.0) -> float:
    return clamp(float(np.median(row["members"])))


def shrink_to_half(row: dict, weight: float) -> float:
    return clamp(weight * row["forecast"] + (1.0 - weight) * 0.5)


def shrink_to_base_rate(row: dict, weight: float) -> float:
    """Toward the outside view's base rate; a row without one is pulled toward 50%."""
    target = row["base_rate"] if row.get("base_rate") is not None else 0.5
    return clamp(weight * row["forecast"] + (1.0 - weight) * target)


def market_anchor(row: dict, weight: float) -> float:
    """Toward the market price when a market exists; otherwise the bot's own forecast."""
    if row.get("market") is None:
        return row["forecast"]
    return clamp(weight * row["forecast"] + (1.0 - weight) * row["market"])


# Candidates whose weight is fitted on the tuning rows.
TUNABLE: dict[str, Callable[[dict, float], float]] = {
    "shrink to 50%": shrink_to_half,
    "shrink to outside-view base rate": shrink_to_base_rate,
    "market anchor": market_anchor,
}
FIXED: dict[str, Callable[[dict, float], float]] = {"median instead of mean": median}


def mean_brier(rows: list[dict], fn: Callable[[dict, float], float], weight: float = 1.0) -> float:
    return float(np.mean([(fn(r, weight) - outcome(r)) ** 2 for r in rows]))


def fit_weight(rows: list[dict], fn: Callable[[dict, float], float]) -> float:
    """The weight with the lowest tuning Brier; ties go to the weight nearest 1 (the smallest change)."""
    return min(WEIGHTS, key=lambda w: (round(mean_brier(rows, fn, w), 12), 1.0 - w))


def paired_difference(candidate: np.ndarray, reference: np.ndarray, outcomes: np.ndarray, seed: int = 0) -> dict:
    """Mean Brier of `candidate` minus that of `reference`, with a 95% bootstrap interval. Negative favours it."""
    diff = brier(candidate, outcomes) - brier(reference, outcomes)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(BOOTSTRAP_SAMPLES, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "low": float(low), "high": float(high)}


def evaluate(
    tuning: list[dict], holdout: list[dict], extra: dict[str, tuple[list[dict], list[dict]]] | None = None
) -> dict:
    """Fit on tuning, score each candidate once on the holdout.

    `extra` maps a name to (tuning rows, holdout rows) of a run with a different prompt, scored as is.
    """
    report = {
        "n_tuning": len(tuning),
        "n_holdout": len(holdout),
        "yes_rate_tuning": float(np.mean([outcome(r) for r in tuning])),
        "yes_rate_holdout": float(np.mean([outcome(r) for r in holdout])),
        "market_coverage_holdout": float(np.mean([r.get("market") is not None for r in holdout])),
        "candidates": {},
    }
    present_by_title = {r["title"]: r for r in holdout}
    runs: dict[str, tuple[Callable, float, list[dict], list[dict]]] = {
        "present bot": (present, 1.0, tuning, holdout),
        "constant 50%": (coin, 1.0, tuning, holdout),
    }
    for name, fn in FIXED.items():
        runs[name] = (fn, 1.0, tuning, holdout)
    for name, fn in TUNABLE.items():
        runs[name] = (fn, fit_weight(tuning, fn), tuning, holdout)
    for name, (t_rows, h_rows) in (extra or {}).items():
        runs[name] = (present, 1.0, t_rows, h_rows)
    for name, (fn, weight, t_rows, h_rows) in runs.items():
        entry = {
            "weight": weight,
            "tuning_brier": mean_brier(t_rows, fn, weight),
            "holdout_brier": mean_brier(h_rows, fn, weight),
            "holdout_n": len(h_rows),
        }
        # Pair each holdout row with the present bot's row for the same question.
        pairs = [(r, present_by_title[r["title"]]) for r in h_rows if r["title"] in present_by_title]
        entry["paired_n"] = len(pairs)
        if pairs:
            candidate = np.array([fn(r, weight) for r, _ in pairs])
            reference = np.array([p["forecast"] for _, p in pairs])
            y = np.array([outcome(r) for r, _ in pairs])
            entry["vs_present"] = paired_difference(candidate, reference, y)
            entry["vs_coin"] = paired_difference(candidate, np.full(len(y), 0.5), y)
        report["candidates"][name] = entry
    return report
