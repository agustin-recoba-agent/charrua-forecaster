"""Past GAAP surprises, from the panel, for the GAAP EPS forecaster."""

from __future__ import annotations

from datetime import date

import numpy as np

from charrua_forecaster.pulse.data import Surprise

OWN_QUARTERS = 4  # how many of a company's latest quarters set its recent gap


def own_surprises(history: list[Surprise], before: date) -> list[float]:
    """The company's GAAP surprises reported before `before`, oldest first."""
    return [
        s.gaap_relative for s in sorted(history, key=lambda s: s.reported) if s.reported < before and s.gaap is not None
    ]


def pooled_raw(panel: dict[str, list[Surprise]], before: date, exclude: str = "") -> list[float]:
    """Every GAAP surprise reported before `before` by the other companies."""
    return [value for symbol, rows in panel.items() if symbol != exclude for value in own_surprises(rows, before)]


def pooled_errors(panel: dict[str, list[Surprise]], before: date, exclude: str = "") -> list[float]:
    """Past errors of the rule "GAAP surprise = the mean of the company's earlier ones", before `before`."""
    errors = []
    for symbol, rows in panel.items():
        if symbol == exclude:
            continue
        ordered = [s for s in sorted(rows, key=lambda s: s.reported) if s.gaap is not None and s.reported < before]
        for index in range(1, len(ordered)):
            earlier = [s.gaap_relative for s in ordered[max(0, index - OWN_QUARTERS) : index]]
            errors.append(ordered[index].gaap_relative - float(np.mean(earlier)))
    return errors
