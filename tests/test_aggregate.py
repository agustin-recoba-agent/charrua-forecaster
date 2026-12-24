import pytest

from charrua_forecaster import aggregate, numeric

from .fakes import question


def test_binary_mean_is_clamped():
    assert aggregate.binary([0.99, 0.995, 1.0], (0.03, 0.97)) == 0.97
    assert aggregate.binary([0.2, 0.4], (0.03, 0.97)) == pytest.approx(0.3)


def test_binary_shrinks_toward_half_before_the_clamp():
    assert aggregate.binary([0.9, 0.9], (0.03, 0.97), shrink=0.6) == pytest.approx(0.74)
    assert aggregate.binary([0.1], (0.03, 0.97), shrink=0.0) == pytest.approx(0.5)
    assert aggregate.binary([1.0], (0.03, 0.97), shrink=0.6) == pytest.approx(0.8)


def test_multiple_choice_floor_and_sum():
    result = aggregate.multiple_choice([{"A": 1.0, "B": 0.0}, {"A": 0.9, "B": 0.1}], floor=0.01)
    assert sum(result.values()) == pytest.approx(1.0)
    assert result["B"] > 0.04


def test_mean_of_valid_cdfs_is_valid():
    q = question("numeric")
    low = numeric.from_percentiles({2.5: 1, 50: 10, 97.5: 20}, q)
    high = numeric.from_percentiles({2.5: 60, 50: 80, 97.5: 99}, q)
    numeric.check(aggregate.continuous([low, high]), q)


def test_spread():
    assert aggregate.spread([0.2, 0.6, 0.4]) == pytest.approx(0.4)
    assert aggregate.spread([{"A": 0.5, "B": 0.5}, {"A": 0.9, "B": 0.1}]) == pytest.approx(0.4)
    assert aggregate.spread([]) == 0.0
