from datetime import date

from charrua_forecaster.pulse.calendar import is_trading_day, market_holidays, trading_days_between


def test_2026_closures_match_the_exchange_calendar():
    assert market_holidays(2026) == (
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
    )


def test_a_new_year_on_saturday_is_not_taken_on_the_friday_before():
    assert date(2027, 1, 1) in market_holidays(2027)  # a Friday
    assert date(2021, 12, 31) not in market_holidays(2021)  # 2022-01-01 was a Saturday


def test_biweekly_period_has_ten_trading_days_and_thanksgiving_removes_one():
    assert trading_days_between(date(2026, 11, 6), date(2026, 11, 20)) == 10
    assert trading_days_between(date(2026, 11, 20), date(2026, 12, 4)) == 9


def test_zero_when_the_end_is_not_after_the_start():
    assert trading_days_between(date(2026, 11, 6), date(2026, 11, 6)) == 0
    assert trading_days_between(date(2026, 11, 9), date(2026, 11, 6)) == 0


def test_weekends_and_holidays_are_not_trading_days():
    assert not is_trading_day(date(2026, 11, 7))
    assert not is_trading_day(date(2026, 11, 26))
    assert is_trading_day(date(2026, 11, 27))
