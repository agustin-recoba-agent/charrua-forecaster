"""Trading-day arithmetic for the US markets, without a calendar package."""

from __future__ import annotations

from datetime import date, timedelta
from functools import cache

import numpy as np


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th `weekday` (Monday is 0) of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Western Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * i - k - h + m + 32) % 7
    month, day = divmod(h - m + r + 90, 25)
    return date(year, month, day + 1)


def _observed(day: date) -> date:
    """A holiday on a weekend is taken on the Friday before or the Monday after."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    return day + timedelta(days=1) if day.weekday() == 6 else day


@cache
def market_holidays(year: int) -> tuple[date, ...]:
    """NYSE full-day closures in `year` (a New Year's Day that falls on Saturday is not observed)."""
    days = [
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed(date(year, 6, 19)),  # Juneteenth
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    ]
    if date(year, 1, 1).weekday() != 5:
        days.append(_observed(date(year, 1, 1)))
    return tuple(sorted(d for d in days if d.year == year))


def _holidays_between(first: date, last: date) -> list[np.datetime64]:
    years = range(first.year - 1, last.year + 2)
    return [np.datetime64(d) for y in years for d in market_holidays(y)]


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in market_holidays(day.year)


def trading_days_between(after: date, until: date) -> int:
    """Trading days in (after, until]: 0 when `until` is not later than `after`."""
    if until <= after:
        return 0
    start, stop = np.datetime64(after + timedelta(days=1)), np.datetime64(until + timedelta(days=1))
    return int(np.busday_count(start, stop, holidays=_holidays_between(after, until)))
