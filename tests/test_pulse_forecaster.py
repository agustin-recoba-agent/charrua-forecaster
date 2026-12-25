from datetime import UTC, date, datetime

import numpy as np
import pytest

from charrua_forecaster import numeric
from charrua_forecaster.config import ALL_PULSE_KINDS
from charrua_forecaster.pulse import forecaster, scoring
from charrua_forecaster.pulse.data import Consensus
from charrua_forecaster.pulse.forecaster import PulseForecaster, data_cutoff, predict
from charrua_forecaster.pulse.spec import Spec
from charrua_forecaster.questions import BINARY

from .pulse_fakes import CLOSE, SPREAD_TITLE, FakeData, pulse_question, surprise_panel, walk
from .test_pulse_spec import eps_question

LAST = date(2026, 11, 6)  # the Friday before the period that starts on 2026-11-09


def provider():
    return FakeData({"NQ": walk(LAST, 1800, 0.013, 1), "ES": walk(LAST, 1800, 0.010, 2, drift=0.0003)})


NOW = datetime(2026, 11, 8, 12, tzinfo=UTC)


def test_data_cutoff_waits_for_the_day_to_end():
    assert data_cutoff(datetime(2026, 11, 6, 15, tzinfo=UTC)) == date(2026, 11, 5)
    assert data_cutoff(datetime(2026, 11, 6, 23, 30, tzinfo=UTC)) == date(2026, 11, 6)


def test_a_relative_return_becomes_a_valid_cdf_centred_near_zero():
    question = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    result = PulseForecaster(provider(), kinds=ALL_PULSE_KINDS).forecast(question, NOW)
    cdf = result.value
    numeric.check(cdf, question)
    assert numeric.quantile(cdf, 0.5, question) == pytest.approx(0, abs=1.5)
    assert result.payload == {"continuous_cdf": cdf}
    assert result.data_through == LAST
    assert "Statistical forecast, no model run" in result.comment and "Yahoo Nasdaq-100 futures" in result.comment


def test_the_forecast_uses_only_data_before_the_cutoff():
    data = provider()
    spec = Spec("spread", date(2026, 11, 9), date(2026, 11, 20), assets=("NQ", "ES"))
    early = predict(spec, data, date(2026, 10, 30))
    assert early.data_through == date(2026, 10, 30)
    assert predict(spec, data, date(2026, 11, 6)).data_through == LAST


def test_an_unrecognised_question_is_left_to_the_model_pipeline():
    other = pulse_question("Will it rain in Montevideo?", "x", CLOSE)
    assert PulseForecaster(provider(), kinds=ALL_PULSE_KINDS).forecast(other, NOW) is None


def test_a_kind_that_is_switched_off_is_not_forecast():
    question = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    assert PulseForecaster(provider(), kinds=("vix_max",)).forecast(question, NOW) is None


def test_a_source_failure_falls_back_instead_of_raising():
    class Broken(FakeData):
        def bars(self, key):
            raise RuntimeError("yahoo is down")

    question = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    assert PulseForecaster(Broken({}), kinds=ALL_PULSE_KINDS).forecast(question, NOW) is None


def test_a_history_too_short_falls_back():
    short = FakeData({"NQ": walk(LAST, 200, 0.01, 1), "ES": walk(LAST, 200, 0.01, 2)})
    question = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    assert PulseForecaster(short, kinds=ALL_PULSE_KINDS).forecast(question, NOW) is None


def test_a_period_in_the_past_is_not_forecast():
    question = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    assert (
        PulseForecaster(provider(), kinds=ALL_PULSE_KINDS).forecast(question, datetime(2026, 12, 20, tzinfo=UTC))
        is None
    )


def test_a_binary_outperform_question_gets_the_probability_of_a_positive_spread():
    title = "Will Nasdaq-100 Futures outperform S&P 500 Futures in total price return over the following 2 weeks?"
    question = pulse_question(title, "Nov 9 - Nov 20", CLOSE, type=BINARY, unit="", lower=None, upper=None)
    result = PulseForecaster(provider(), kinds=ALL_PULSE_KINDS).forecast(question, NOW)
    assert 0.02 <= result.value <= 0.98 and result.payload == {"probability_yes": result.value}


def test_vix_and_levels_produce_valid_cdfs():
    rng = np.random.default_rng(3)
    vix = walk(LAST, 2500, 0.04, 5, start=16.0)
    ust = walk(LAST, 2500, 0.01, 6, start=4.2)
    hy = walk(LAST, 800, 0.02, 7, start=3.5)
    data = FakeData({"VIX": vix, "UST10Y": ust, "HYOAS": hy})
    del rng
    cases = [
        ("What will be the maximum intraday value of the VIX over these biweekly periods in Q4 2026?", "", 10, 70),
        ("What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026?", "%", 0, 400),
        (
            "What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread "
            "for these biweekly periods of Q4 2026?",
            "%",
            0,
            100,
        ),
    ]
    for title, unit, low, high in cases:
        question = pulse_question(title, "Nov 9 - Nov 20", CLOSE, unit=unit, lower=low, upper=high)
        result = PulseForecaster(data, kinds=ALL_PULSE_KINDS).forecast(question, NOW)
        assert result is not None, title
        numeric.check(result.value, question)


def eps_data(consensus=2.47, quarter_end=date(2026, 10, 25), gaap_gap=-0.10):
    row = Consensus(quarter_end, consensus, 2.3, 2.7, 40)
    history = {"NVDA": surprise_panel(1, gaap_gap=gaap_gap)["S0"], "TSLA": surprise_panel(1, gaap_gap=gaap_gap)["S0"]}
    return FakeData({}, row, history)


def eps_forecast(question, gaap_gap=-0.10, **kwargs):
    panel = surprise_panel(gaap_gap=gaap_gap)
    return PulseForecaster(eps_data(gaap_gap=gaap_gap), panel=panel, **kwargs).forecast(question, NOW)


def median(forecast, question):
    return numeric.quantile(forecast.value, 0.5, question)


def test_eps_with_an_adjusted_basis_uses_the_consensus_and_surprise_history():
    question = eps_question(
        description="non-GAAP diluted EPS as reported", close_time=datetime(2026, 11, 17, 21, tzinfo=UTC)
    )
    forecast = eps_forecast(question)
    numeric.check(forecast.value, question)
    assert median(forecast, question) == pytest.approx(2.47 * 1.04, abs=0.12)
    assert forecast.data_through is None and "adjusted consensus 2.47" in forecast.comment


def test_a_gaap_question_never_uses_the_adjusted_consensus_raw():
    """GAAP runs 10% under the adjusted consensus in the history, so the forecast centres near 90% of it."""
    question = eps_question(description="GAAP diluted EPS as reported")
    forecast = eps_forecast(question)
    numeric.check(forecast.value, question)
    assert median(forecast, question) == pytest.approx(2.47 * 0.90, abs=0.12)
    assert median(forecast, question) < 2.47 * 0.97
    assert "GAAP EPS from the adjusted consensus" in forecast.comment and "SEC XBRL" in forecast.comment


def test_with_no_text_the_basis_the_results_prove_for_the_company_is_used():
    forecast = eps_forecast(eps_question("Nvidia"))  # no description: NVDA's published results are GAAP
    assert forecast is not None and "GAAP EPS" in forecast.comment
    assert eps_forecast(eps_question("Tesla")) is None  # no text and no evidence for Tesla: the pipeline answers


def test_the_text_wins_over_the_evidence():
    question = eps_question("Nvidia", description="Adjusted EPS excluding stock compensation")
    assert "adjusted consensus 2.47" in eps_forecast(question).comment
    both = eps_question("Nvidia", description="GAAP EPS; non-GAAP is not used")
    assert eps_forecast(both).comment.startswith("**Forecast:**")  # names both: falls to the evidence, GAAP


def test_a_gaap_question_with_no_gaap_history_falls_back_instead_of_using_the_adjusted_figure():
    question = eps_question(description="GAAP diluted EPS")
    data = FakeData({}, Consensus(date(2026, 10, 25), 2.47), {"NVDA": surprise_panel(1)["S0"]})
    assert PulseForecaster(data, panel=surprise_panel()).forecast(question, NOW) is None


@pytest.mark.parametrize(
    ("description", "company", "consensus_end"),
    [
        ("non-GAAP EPS", "Nvidia", date(2026, 7, 26)),  # the consensus is for the quarter already reported
        ("non-GAAP EPS", "Some Startup Holdings", date(2026, 10, 25)),
    ],
)
def test_eps_falls_back_when_the_quarter_or_company_do_not_match(description, company, consensus_end):
    question = eps_question(company, description)
    assert (
        PulseForecaster(eps_data(quarter_end=consensus_end), panel=surprise_panel(gaap_gap=-0.1)).forecast(
            question, NOW
        )
        is None
    )


def test_a_kind_set_to_the_calibrated_normal_uses_it_for_every_kind():
    spread = pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE)
    result = PulseForecaster(provider(), kinds=ALL_PULSE_KINDS, normal_kinds=("NQ-ES",)).forecast(spread, NOW)
    numeric.check(result.value, spread)
    assert "normal with the root mean square" in result.comment
    eps = eps_forecast(eps_question(description="GAAP EPS"), normal_kinds=("eps",))
    assert eps is not None and "GAAP EPS from the adjusted consensus" in eps.comment
    vix = pulse_question(
        "What will be the maximum intraday value of the VIX over these biweekly periods in Q4 2026?",
        "Nov 9 - Nov 20",
        CLOSE,
        unit="",
        lower=10,
        upper=70,
    )
    data = FakeData({"VIX": walk(LAST, 2500, 0.04, 5, start=16.0), "UST10Y": walk(LAST, 2500, 0.01, 6, start=4.2)})
    assert (
        "normal on the last close"
        in PulseForecaster(data, kinds=ALL_PULSE_KINDS, normal_kinds=("vix_max",)).forecast(vix, NOW).comment
    )
    ust = pulse_question(
        "What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026?",
        "Nov 9 - Nov 20",
        CLOSE,
        unit="%",
        lower=0,
        upper=400,
    )
    assert (
        "normal with the root mean square of past changes"
        in PulseForecaster(data, kinds=ALL_PULSE_KINDS, normal_kinds=("ust10y",)).forecast(ust, NOW).comment
    )


def test_scoring_helpers_agree_with_the_platform_grid():
    question = scoring.make_question(-5, 5)
    normal = scoring.normal_predictive(0.0, 1.0)
    cdf = scoring.to_cdf(normal, question)
    assert scoring.log_score(cdf, question, 0.0) > scoring.log_score(cdf, question, 3.0)
    assert scoring.crps(cdf, question, 0.0) < scoring.crps(cdf, question, 3.0)
    assert scoring.covers(cdf, question, 0.2, 0.5) and not scoring.covers(cdf, question, 2.5, 0.5)
    assert forecaster.BINARY_CLAMP == (0.02, 0.98)
