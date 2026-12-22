import numpy as np
import pytest

from charrua_forecaster import numeric

from .fakes import question

PERCENTILES = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)


def pct(values):
    return dict(zip(PERCENTILES, values, strict=True))


CASES = {
    "linear, both bounds open": question("numeric"),
    "log scale, closed lower": question("numeric", lower=1.0, upper=1e6, zero_point=0.0, open_lower=False),
    "both bounds closed": question("numeric", open_lower=False, open_upper=False),
    "discrete, 11 bins": question("discrete"),
    "discrete, 3 bins": question("discrete", lower=-0.5, upper=2.5, cdf_size=4, open_upper=False),
    "date": question("date"),
}


@pytest.mark.parametrize("name", CASES)
def test_cdf_is_valid_for_every_scaling(name):
    q = CASES[name]
    span = q.upper - q.lower
    values = [q.lower + span * f for f in (0.05, 0.1, 0.15, 0.3, 0.45, 0.6, 0.75, 0.8, 0.9)]
    cdf = numeric.from_percentiles(pct(values), q, widen=1.25)
    numeric.check(cdf, q)
    assert len(cdf) == q.cdf_size
    assert all(b > a for a, b in zip(cdf, cdf[1:], strict=False))


@pytest.mark.parametrize(
    "values",
    [
        [50] * 9,  # a point mass
        [-500, -400, -300, -200, -100, -50, -20, -10, -5],  # all below an open range
        [200, 300, 400, 500, 600, 700, 800, 900, 1000],  # all above an open range
        [10, 9, 8, 30, 50, 40, 70, 90, 95],  # not increasing
    ],
)
def test_bad_percentiles_still_give_a_valid_cdf(values):
    q = question("numeric")
    numeric.check(numeric.from_percentiles(pct(values), q), q)


def test_mass_outside_a_closed_range_falls_back_to_flat():
    q = question("numeric", open_lower=False, open_upper=False)
    cdf = numeric.from_percentiles(pct([200, 300, 400, 500, 600, 700, 800, 900, 1000]), q)
    numeric.check(cdf, q)


def test_median_survives_the_round_trip():
    q = question("numeric")
    cdf = numeric.from_percentiles(pct([10, 15, 20, 30, 40, 50, 60, 65, 70]), q)
    assert numeric.quantile(cdf, 0.5, q) == pytest.approx(40, abs=1.0)


def test_widening_moves_tails_out_and_keeps_the_median():
    q = question("numeric")
    values = pct([30, 32, 34, 37, 40, 43, 46, 48, 50])
    narrow, wide = numeric.from_percentiles(values, q), numeric.from_percentiles(values, q, widen=1.5)
    assert numeric.quantile(wide, 0.025, q) < numeric.quantile(narrow, 0.025, q)
    assert numeric.quantile(wide, 0.5, q) == pytest.approx(numeric.quantile(narrow, 0.5, q), abs=0.5)


def test_grid_round_trip_on_a_log_scale():
    q = CASES["log scale, closed lower"]
    for value in (1.0, 37.0, 5000.0, 1e6):
        position = float(numeric.to_grid([value], q)[0])
        assert numeric.from_grid(position, q) == pytest.approx(value, rel=1e-9)


def test_check_rejects_a_flat_step():
    q = question("numeric")
    cdf = list(np.linspace(0.01, 0.99, q.cdf_size))
    cdf[100] = cdf[99]
    with pytest.raises(numeric.CdfError):
        numeric.check(cdf, q)


def test_outcome_bins():
    q = question("numeric")
    assert numeric.outcome_bin("below_lower_bound", q) == 0
    assert numeric.outcome_bin("above_upper_bound", q) == 201
    assert numeric.outcome_bin("0.1", q) == 1
    assert numeric.outcome_bin("99.99", q) == 200
    assert numeric.outcome_bin("-3", q) == 0
