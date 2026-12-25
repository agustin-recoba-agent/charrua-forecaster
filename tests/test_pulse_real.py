from datetime import date

import pytest

from charrua_forecaster.pulse import real
from charrua_forecaster.pulse.data import Surprise

from .pulse_fakes import surprise_panel


def published(**kw):
    base = {
        "edition": "market-pulse-26q4",
        "post_id": 45995,
        "question_id": 1,
        "kind": "eps",
        "company": "NVDA",
        "group": "What will the first reported earnings per share after September 2026 be for the following companies?",
        "label": "Nvidia",
        "title": "t",
        "question_unit": "$",
        "result_text": "2.1 $",
        "value": 2.1,
        "bound": None,
        "close_time": "2026-11-17T21:00:00Z",
        "range_min": 1.495,
        "range_max": 3.495,
        "inbound_outcome_count": 200,
        "source_url": "https://www.metaculus.com/questions/45995/",
    }
    return base | kw


def test_a_result_printed_with_a_bound_lies_beyond_that_end_of_the_range():
    assert real._outcome(published(bound="below", value=5.345, range_min=5.345)) < 5.345
    assert real._outcome(published(bound="above", value=3.255, range_max=3.255)) > 3.255
    assert real._outcome(published()) == 2.1


def test_eps_cases_pair_each_result_with_the_first_report_after_the_month_and_score_four_forecasters():
    panel = surprise_panel(gaap_gap=-0.1)
    panel["NVDA"] = [Surprise(date(2026, 11, 17), 2.68, 2.47, "2026-10", 2.3), *panel["S1"]]
    panel["NVDA"][1:] = [
        Surprise(date(2026, 5, 20), 1.87, 1.7, "2026-04", 1.6),
        Surprise(date(2026, 8, 26), 2.22, 2.09, "2026-07", 2.0),
    ]
    cases = real.score_eps([published()], panel)
    assert len(cases) == 1 and cases[0]["consensus"] == 2.47
    assert [s["forecaster"] for s in cases[0]["scores"]] == [
        "GAAP model",
        "adjusted model used raw",
        "calibrated normal",
        "wide normal",
    ]


def test_a_result_with_no_report_in_the_panel_window_is_left_out():
    panel = surprise_panel(gaap_gap=-0.1)
    panel["NVDA"] = [Surprise(date(2026, 2, 25), 1.57, 1.45, "2026-01", 1.4)]
    assert real.score_eps([published()], panel) == []


def test_summary_averages_each_forecaster():
    cases = [
        {"scores": [{"forecaster": "a", "log": 1.0, "crps": 2.0}]},
        {"scores": [{"forecaster": "a", "log": 3.0, "crps": 4.0}]},
    ]
    assert real.summarize(cases) == {"cases": 2, "by_forecaster": {"a": {"log_score": 2.0, "crps": 3.0}}}
    assert real.summarize([]) == {"cases": 0, "by_forecaster": {}}
    assert pytest.approx(1.0) == 1.0
