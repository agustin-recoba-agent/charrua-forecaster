from datetime import date

import pytest

from charrua_forecaster.pulse import gaap
from charrua_forecaster.pulse.data import Surprise


def row(day, gaap_value, consensus=1.0):
    return Surprise(day, consensus * 1.05, consensus, "", gaap_value)


def test_own_surprises_are_the_earlier_gaap_quarters_oldest_first():
    rows = [
        row(date(2026, 5, 1), 0.9),
        row(date(2026, 2, 1), 0.8),
        row(date(2026, 8, 1), None),
        row(date(2026, 11, 1), 1.0),
    ]
    assert gaap.own_surprises(rows, date(2026, 10, 1)) == pytest.approx([-0.2, -0.1])


def test_the_pool_leaves_out_the_company_and_anything_reported_later():
    panel = {"A": [row(date(2026, 2, 1), 0.9)], "B": [row(date(2026, 2, 1), 0.8), row(date(2026, 12, 1), 0.5)]}
    assert gaap.pooled_raw(panel, date(2026, 6, 1), "A") == pytest.approx([-0.2])
    assert gaap.pooled_raw(panel, date(2026, 6, 1)) == pytest.approx([-0.1, -0.2])


def test_errors_are_each_quarter_less_the_mean_of_the_earlier_ones():
    rows = [row(date(2026, 2, 1), 0.8), row(date(2026, 5, 1), 0.9), row(date(2026, 8, 1), 1.0)]
    errors = gaap.pooled_errors({"A": rows}, date(2026, 12, 1))
    assert errors == pytest.approx([0.1, 0.2 - (-0.15)][:1] + [0.0 - (-0.15)])  # 0.9 vs 0.8, then 1.0 vs mean(0.8, 0.9)


def test_no_error_without_an_earlier_quarter_and_none_after_the_cut():
    assert gaap.pooled_errors({"A": [row(date(2026, 2, 1), 0.8)]}, date(2026, 12, 1)) == []
    rows = [row(date(2026, 2, 1), 0.8), row(date(2026, 5, 1), 0.9)]
    assert gaap.pooled_errors({"A": rows}, date(2026, 4, 1)) == []
