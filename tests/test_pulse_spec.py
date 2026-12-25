from datetime import UTC, date, datetime

import pytest

from charrua_forecaster.pulse.spec import EPS, LEVEL, SPREAD, VIX_MAX, eps_basis, parse_spec
from charrua_forecaster.questions import BINARY, DISCRETE

from .pulse_fakes import CLOSE, SPREAD_TITLE, pulse_question


def test_a_relative_return_names_both_assets_and_the_period():
    spec = parse_spec(pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE))
    assert (spec.kind, spec.assets) == (SPREAD, ("NQ", "ES"))
    assert (spec.start, spec.end) == (date(2026, 11, 9), date(2026, 11, 20))


@pytest.mark.parametrize(
    ("title", "assets"),
    [
        (
            "How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods?",
            ("GC", "ES"),
        ),
        (
            "How much will Crude Oil Futures total price returns exceed S&P 500 Futures's in the following "
            "biweekly periods?",
            ("CL", "ES"),
        ),
        (
            "How much will Nvidia's stock price returns exceed Microsoft's in these biweekly periods of Q4 2026?",
            ("NVDA", "MSFT"),
        ),
        (
            "How much will Nvidia\N{RIGHT SINGLE QUOTATION MARK}s stock price returns exceed "
            "Apple\N{RIGHT SINGLE QUOTATION MARK}s in the following biweekly periods?",
            ("NVDA", "AAPL"),
        ),
    ],
)
def test_the_other_return_questions(title, assets):
    assert parse_spec(pulse_question(title, "Nov 9 - Nov 20", CLOSE, upper=20.0, lower=-20.0)).assets == assets


def test_a_period_that_crosses_the_year_gets_the_right_end():
    close = datetime(2026, 12, 21, 4, tzinfo=UTC)
    spec = parse_spec(pulse_question(SPREAD_TITLE, "Dec 21 - Jan 1", close))
    assert (spec.start, spec.end) == (date(2026, 12, 21), date(2027, 1, 1))


def test_a_label_without_a_second_month_and_a_wider_range_note():
    spec = parse_spec(pulse_question(SPREAD_TITLE, "Nov 9-20 (wider range)", CLOSE))
    assert (spec.start, spec.end) == (date(2026, 11, 9), date(2026, 11, 20))


def test_vix_and_levels():
    vix = "What will be the maximum intraday value of the VIX over these biweekly periods in Q4 2026?"
    assert parse_spec(pulse_question(vix, "Nov 9 - Nov 20", CLOSE, unit="", lower=10, upper=70)).kind == VIX_MAX
    ust = "What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026?"
    spec = parse_spec(pulse_question(ust, "Nov 9 - Nov 20", CLOSE, unit="%", lower=3.5, upper=5.5))
    assert (spec.kind, spec.series) == (LEVEL, "UST10Y")
    hy = (
        "What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread "
        "for these biweekly periods of Q4 2026?"
    )
    assert parse_spec(pulse_question(hy, "Nov 9 - Nov 20", CLOSE, unit="%", lower=2, upper=10)).series == "HYOAS"


def test_a_binary_outperform_question():
    title = "Will Gold Futures outperform S&P 500 Futures in total price return over the following 2 weeks?"
    spec = parse_spec(pulse_question(title, "Nov 9 - Nov 20", CLOSE, type=BINARY, unit="", lower=None, upper=None))
    assert (spec.assets, spec.binary) == (("GC", "ES"), True)


@pytest.mark.parametrize(
    "question",
    [
        pulse_question(
            "How much will Bitcoin total price returns exceed S&P 500 Futures in these biweekly periods?",
            "Nov 9 - Nov 20",
            CLOSE,
        ),
        pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", CLOSE, unit="USD"),  # not a percentage-point spread
        pulse_question(SPREAD_TITLE, "Nov 16 - Nov 27", CLOSE),  # label does not start near the close
        pulse_question(SPREAD_TITLE, "Q4", CLOSE),
        pulse_question(SPREAD_TITLE, "Nov 9 - Nov 20", None),
        pulse_question(
            "What will the first reported revenues after September 2026 be for the following companies?",
            "Nvidia",
            CLOSE,
            unit="Billion $",
        ),
        pulse_question(
            "What will be NVIDIA's forward guidance in its Q3 FY2027 earnings release?",
            "Revenue",
            CLOSE,
            unit="Billion $",
        ),
    ],
)
def test_anything_unclear_is_not_recognised(question):
    assert parse_spec(question) is None


EPS_TITLE = "What will the first reported earnings per share after September 2026 be for the following companies?"


def eps_question(company="Nvidia", description="", **kw):
    return pulse_question(
        EPS_TITLE, company, CLOSE, unit="$", lower=1.495, upper=3.495, type=DISCRETE, description=description, **kw
    )


def test_eps_question_names_company_boundary_and_the_basis_in_its_text():
    spec = parse_spec(eps_question(description="Resolves to the non-GAAP diluted EPS in the press release."))
    assert (spec.kind, spec.company, spec.boundary, spec.eps_basis) == (EPS, "NVDA", date(2026, 9, 30), "adjusted")
    assert parse_spec(eps_question("Apple", "GAAP diluted EPS")).eps_basis == "gaap"
    assert parse_spec(eps_question("Tesla")).eps_basis == ""


def test_eps_basis_is_empty_when_the_text_names_both():
    assert eps_basis("GAAP EPS, or non-GAAP if the company does not report one") == ""
    assert eps_basis("Adjusted EPS") == "adjusted"
    assert eps_basis("") == ""


def test_an_unknown_company_is_not_recognised():
    assert parse_spec(eps_question("Some Startup Holdings")) is None
