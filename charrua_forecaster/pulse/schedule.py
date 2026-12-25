"""When a Market Pulse question gets a first forecast and when it gets an update.

Spot scoring counts only the forecast standing at a question's close, so a question is forecast as soon as it
opens and updated once the close is near. FutureEval and MiniBench questions never reach this code: they keep
their one forecast.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from charrua_forecaster.config import Settings
from charrua_forecaster.pulse.forecaster import PulseForecast
from charrua_forecaster.questions import BINARY, Question

BAR_READY_HOUR = 23  # a daily bar counts from 23:00 UTC of its date, as in forecaster.data_cutoff


def update_due(question: Question, settings: Settings, now: datetime) -> bool:
    """A Market Pulse question that has our forecast, is inside the update window and was last forecast a while ago."""
    if not settings.is_pulse(question.tournament) or not question.already_forecast or question.close_time is None:
        return False
    if question.my_forecast_time is None:
        return False  # without the time of our forecast an update could repeat itself: keep the one forecast
    window_start = question.close_time - timedelta(hours=settings.pulse_update_hours)
    last_start = question.close_time - timedelta(minutes=settings.min_minutes_before_close)
    if not window_start <= now < last_start:
        return False
    return now - question.my_forecast_time >= timedelta(minutes=settings.pulse_min_update_minutes)


def worth_posting(question: Question, forecast: PulseForecast, settings: Settings) -> bool:
    """Whether an update says something new: a price bar that came after our forecast, or a CDF that moved."""
    standing = question.my_forecast_time
    if standing is None:
        return False
    if forecast.data_through is not None:
        bar_ready = datetime.combine(forecast.data_through, datetime.min.time(), standing.tzinfo) + timedelta(
            hours=BAR_READY_HOUR
        )
        if bar_ready > standing:
            return True
    return moved(question, forecast.value, settings.pulse_change_threshold)


def moved(question: Question, value, threshold: float) -> bool:
    """Whether the new forecast moved from the standing one by `threshold` (False if they cannot be compared)."""
    old = question.my_forecast_values
    if not old:
        return False
    if question.type == BINARY:
        return len(old) == 2 and abs(old[1] - float(value)) >= threshold
    if not isinstance(value, list) or len(old) != len(value):
        return False
    return max(abs(a - b) for a, b in zip(old, value, strict=True)) >= threshold
