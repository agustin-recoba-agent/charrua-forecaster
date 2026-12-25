from datetime import date, timedelta

import numpy as np

from charrua_forecaster.pulse import backtest
from charrua_forecaster.pulse.backtest import Case, Row
from charrua_forecaster.pulse.models import Params, Predictive
from charrua_forecaster.pulse.scoring import make_question, normal_predictive


def case(start, outcome, sd_model, centre=0.0):
    question = make_question(-10, 10)
    return Case(
        "spread",
        "A-B",
        start,
        question,
        outcome,
        centre,
        1.0,
        lambda params, sd=sd_model: normal_predictive(centre, sd * params.widen),
    )


def test_period_starts_follow_the_biweekly_calendar_through_the_anchor():
    starts = backtest.period_starts(date(2026, 10, 1), date(2026, 12, 31))
    assert starts == [
        date(2026, 10, 12),
        date(2026, 10, 26),
        date(2026, 11, 9),
        date(2026, 11, 23),
        date(2026, 12, 7),
        date(2026, 12, 21),
    ]
    assert all(s.weekday() == 0 for s in backtest.period_starts(date(2008, 1, 1), date(2026, 1, 1)))


def test_summary_reports_scores_and_coverage():
    rows = [
        Row("k", "n", date(2026, 1, 1), 0.5, 1.0, True, True),
        Row("k", "n", date(2026, 1, 2), 1.5, 2.0, False, True),
    ]
    assert backtest.summarize(rows) == {"n": 2, "log_score": 1.0, "crps": 1.5, "coverage50": 0.5, "coverage90": 1.0}
    assert backtest.summarize([]) == {"n": 0}


def test_the_model_that_matches_the_data_beats_both_baselines_and_the_verdict_says_so():
    rng = np.random.default_rng(0)
    days = [date(2019, 1, 1) + timedelta(days=7 * i) for i in range(200)]
    # calm and stormy periods alternate: the model knows which is which, the calibrated normal does not
    sds = [0.5 if i % 2 else 3.0 for i in range(len(days))]
    cases = [case(d, float(rng.normal(0, sd)), sd) for d, sd in zip(days, sds, strict=True)]
    result = backtest.run_group(cases, date(2021, 1, 1), (Params(widen=1.0), Params(widen=3.0)))
    assert result["chosen"]["widen"] == 1.0  # picked on the early part
    assert result["holdout"]["model"]["n"] == len([c for c in cases if c.start >= date(2021, 1, 1)])
    assert backtest.beats_baselines(result)


def test_a_model_no_better_than_the_calibrated_normal_is_not_shipped():
    rng = np.random.default_rng(1)
    days = [date(2019, 1, 1) + timedelta(days=7 * i) for i in range(200)]
    cases = [case(d, float(rng.normal(0, 1.0)), 3.0) for d in days]  # the model is far too wide
    result = backtest.run_group(cases, date(2021, 1, 1), (Params(widen=1.0),))
    assert not backtest.beats_baselines(result)


def test_a_group_with_no_holdout_reports_why_instead_of_a_score():
    cases = [case(date(2019, 1, 1), 0.0, 1.0)]
    result = backtest.run_group(cases, date(2021, 1, 1), (Params(),))
    assert "error" in result and not backtest.beats_baselines(result)


def test_a_case_whose_model_cannot_be_built_is_left_out_of_every_score():
    broken = Case("spread", "A-B", date(2022, 1, 1), make_question(-10, 10), 0.0, 0.0, 1.0, lambda params: None)
    assert backtest.evaluate([broken], lambda c: c.build(Params())) == []
    assert isinstance(normal_predictive(0, 1), Predictive)


def gap_result(log_gap, log_se, crps_gap, crps_se):
    return {
        "holdout": {
            "vs_calibrated_normal": {
                "log_gap": log_gap,
                "log_gap_se": log_se,
                "crps_gap": crps_gap,
                "crps_gap_se": crps_se,
            }
        }
    }


def test_a_group_ships_as_the_model_unless_clearly_worse_than_the_calibrated_normal():
    assert backtest.ship_form(gap_result(0.01, 0.02, -0.01, 0.02)) == "model"
    assert backtest.ship_form(gap_result(-0.03, 0.02, 0.01, 0.02)) == "model"  # worse, but within two standard errors
    assert backtest.ship_form({"error": "no cases"}) == "model"


def test_clearly_worse_in_log_score_or_in_crps_ships_the_calibrated_normal_not_the_pipeline():
    assert backtest.ship_form(gap_result(-0.05, 0.02, 0.0, 0.02)) == "calibrated_normal"
    assert backtest.ship_form(gap_result(0.0, 0.02, 0.05, 0.02)) == "calibrated_normal"


def test_run_group_reports_the_ship_form_inputs():
    rng = np.random.default_rng(2)
    days = [date(2019, 1, 1) + timedelta(days=7 * i) for i in range(200)]
    cases = [case(d, float(rng.normal(0, 1.0)), 1.0) for d in days]
    result = backtest.run_group(cases, date(2021, 1, 1), (Params(),))
    assert {"log_gap_se", "crps_gap_se"} <= set(result["holdout"]["vs_calibrated_normal"])
    assert backtest.ship_form(result) in ("model", "calibrated_normal")
