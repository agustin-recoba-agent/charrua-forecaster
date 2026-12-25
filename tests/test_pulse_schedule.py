from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from charrua_forecaster import cli
from charrua_forecaster.config import Settings
from charrua_forecaster.pulse.forecaster import PulseForecast
from charrua_forecaster.pulse.schedule import moved, update_due, worth_posting
from charrua_forecaster.questions import BINARY

from .fakes import NOW, question
from .test_cli import FakeForecaster, FakePlatform

CLOSE = NOW + timedelta(hours=3)
SETTINGS = Settings(tournaments=("market-pulse-26q4", "minibench"), pulse_tournaments=("market-pulse-26q4",))


def standing(hours_ago=5.0, **kw):
    return question(
        question_id=1,
        post_id=1,
        tournament="market-pulse-26q4",
        close_time=CLOSE,
        already_forecast=True,
        my_forecast_time=NOW - timedelta(hours=hours_ago),
        my_forecast_values=(0.2, 0.8),
        type=BINARY,
        **kw,
    )


class FakePulse:
    """Stands in for PulseForecaster: recognises every question and returns a forecast with a fixed value."""

    def __init__(self, value=0.7, data_through=date(2026, 12, 4)):
        self.value, self.data_through, self.calls = value, data_through, 0

    def forecast(self, q, moment):
        self.calls += 1
        return PulseForecast(
            q, self.value, {"probability_yes": self.value}, "**Forecast:** stat", data_through=self.data_through
        )


def test_a_pulse_question_is_updated_only_inside_the_window_and_after_the_minimum_gap():
    assert update_due(standing(), SETTINGS, NOW)
    assert not update_due(standing(), SETTINGS, NOW - timedelta(hours=2))  # 5 h left: the 4 h window is not open yet
    assert not update_due(standing(hours_ago=0.5), SETTINGS, NOW)  # forecast made 30 minutes ago
    assert not update_due(replace(standing(), close_time=NOW + timedelta(minutes=5)), SETTINGS, NOW)  # too close


def test_without_the_time_of_our_forecast_there_is_no_update():
    assert not update_due(replace(standing(), my_forecast_time=None), SETTINGS, NOW)


def test_futureeval_and_minibench_keep_their_one_forecast():
    """A question with our forecast in the final hours is never due, whatever the pulse forecaster would say."""
    for slug in ("minibench", "fall-futureeval-2026"):
        done = replace(standing(), tournament=slug)
        assert not update_due(done, SETTINGS, NOW)
        platform = FakePlatform({"minibench": [done], "market-pulse-26q4": []})
        due, _ = cli.due_questions(platform, SETTINGS, NOW)
        assert due == []
        pulse, model = FakePulse(), FakeForecaster()
        assert cli.run(SETTINGS, platform, model, False, None, None, NOW, pulse=pulse) == 0
        assert platform.posted == [] and pulse.calls == 0 and model.seen == []


def test_an_update_needs_a_price_bar_newer_than_the_standing_forecast():
    forecast = PulseForecast(standing(), 0.8, {}, "", data_through=date(2026, 12, 4))  # the same 0.8 as standing
    old = standing(hours_ago=5)  # forecast at 07:00 on 12-06; the 12-04 bar was ready by 12-04 23:00
    assert not worth_posting(old, forecast, SETTINGS)
    earlier = replace(old, my_forecast_time=datetime(2026, 12, 4, 20, tzinfo=UTC))
    assert worth_posting(earlier, forecast, SETTINGS)


def test_without_a_new_bar_a_big_enough_change_still_counts():
    same_day = PulseForecast(standing(), 0.5, {}, "", data_through=date(2026, 12, 4))
    assert worth_posting(standing(), same_day, SETTINGS)  # 0.8 -> 0.5
    barely = PulseForecast(standing(), 0.795, {}, "", data_through=date(2026, 12, 4))
    assert not worth_posting(standing(), barely, SETTINGS)


def test_a_cdf_update_compares_the_largest_gap_at_any_point():
    q = replace(standing(), type="numeric", my_forecast_values=(0.1, 0.5, 0.9))
    assert moved(q, [0.1, 0.52, 0.9], 0.01)
    assert not moved(q, [0.1, 0.505, 0.9], 0.01)
    assert not moved(q, [0.1, 0.9], 0.01)  # a different grid cannot be compared


def test_the_run_updates_once_and_does_not_repeat_without_news():
    done = standing()
    platform = FakePlatform({"market-pulse-26q4": [done], "minibench": []})
    pulse = FakePulse(value=0.5, data_through=date(2026, 12, 4))
    assert cli.run(SETTINGS, platform, FakeForecaster(), False, None, None, NOW, pulse=pulse) == 0
    assert [p[0] for p in platform.posted] == ["forecast", "comment"]
    # the next run sees our new forecast: made just now, same data, same value
    again = replace(done, my_forecast_time=NOW, my_forecast_values=(0.5, 0.5))
    platform = FakePlatform({"market-pulse-26q4": [again], "minibench": []})
    later = NOW + timedelta(hours=1, minutes=5)
    assert cli.run(SETTINGS, platform, FakeForecaster(), False, None, None, later, pulse=pulse) == 0
    assert platform.posted == []


def test_an_update_never_calls_the_model_pipeline():
    platform = FakePlatform({"market-pulse-26q4": [standing()], "minibench": []})
    model = FakeForecaster()
    pulse = FakePulse()
    pulse.forecast = lambda q, moment: None  # not a recognised question
    assert cli.run(SETTINGS, platform, model, False, None, None, NOW, pulse=pulse) == 0
    assert model.seen == [] and platform.posted == []


def test_a_new_pulse_question_without_a_statistical_forecast_goes_to_the_model_once():
    fresh = question(question_id=2, post_id=2, tournament="market-pulse-26q4", close_time=CLOSE)
    platform = FakePlatform({"market-pulse-26q4": [fresh], "minibench": []})
    pulse = FakePulse()
    pulse.forecast = lambda q, moment: None
    model = FakeForecaster()
    assert cli.run(SETTINGS, platform, model, False, None, None, NOW, pulse=pulse) == 0
    assert [q for q, _ in model.seen] == [2]


def test_a_new_pulse_question_with_a_statistical_forecast_skips_the_model():
    fresh = question(question_id=2, post_id=2, tournament="market-pulse-26q4", close_time=CLOSE + timedelta(days=5))
    platform = FakePlatform({"market-pulse-26q4": [fresh], "minibench": []})
    model = FakeForecaster()
    assert cli.run(SETTINGS, platform, model, False, None, None, NOW, pulse=FakePulse()) == 0
    assert model.seen == [] and [p[0] for p in platform.posted] == ["forecast", "comment"]


def test_pulse_discovery_adds_the_open_edition_by_name_and_dates():
    class Discovering(FakePlatform):
        def active_bot_tournaments(self, now):
            return []

        def active_pulse_tournaments(self, now):
            return ["market-pulse-27q1"]

    base = Settings(tournaments=("minibench",))
    found = cli.with_discovered_tournaments(Discovering({}), base, NOW)
    assert found.tournaments == ("minibench", "market-pulse-27q1")
    assert found.pulse_tournaments == ("market-pulse-27q1",)
    assert found.full_pipeline_tournaments == base.full_pipeline_tournaments
    assert found.is_pulse("market-pulse-27q1") and not found.is_pulse("minibench")


def test_a_configured_slug_counts_as_pulse_and_the_mode_can_be_switched_off():
    assert Settings().is_pulse("market-pulse-26q4")
    assert not Settings(pulse=False).is_pulse("market-pulse-26q4")
    assert Settings.from_env({"MARKET_PULSE": "off"}).pulse is False
    assert Settings.from_env({"PULSE_KINDS": "NQ-ES,vix_max"}).pulse_kinds == ("NQ-ES", "vix_max")
    assert Settings.from_env({"PULSE_NORMAL_KINDS": "GC-ES"}).pulse_normal_kinds == ("GC-ES",)
    assert Settings().pulse_normal_kinds == () and "NQ-ES" in Settings().pulse_kinds
    assert UTC
