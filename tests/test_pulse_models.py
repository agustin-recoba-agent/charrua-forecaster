from datetime import date

import numpy as np
import pytest

from charrua_forecaster.pulse import models
from charrua_forecaster.pulse.models import ModelError, Params, Shape

from .pulse_fakes import walk

LAST = date(2026, 12, 18)


def test_shape_cdf_is_monotone_between_zero_and_one():
    shape = Shape(np.random.default_rng(1).normal(size=2000))
    x = np.linspace(-8, 8, 200)
    cdf = shape.cdf(x)
    assert (np.diff(cdf) >= 0).all() and 0 < cdf[0] < 0.01 and 0.99 < cdf[-1] < 1


def test_shape_needs_a_sample():
    with pytest.raises(ModelError):
        Shape([0.1, 0.2])


def test_volatility_follows_the_recent_regime():
    quiet = np.random.default_rng(0).normal(0, 0.5, 800)
    stormy = np.concatenate([quiet, np.random.default_rng(1).normal(0, 3.0, 40)])
    sigma = models.volatility(stormy, 0.94, 1.0)
    assert sigma[700] < 0.7 and sigma[-1] > 2.0


def test_spread_model_is_calibrated_on_a_random_walk():
    """On walks with constant volatility the 50% and 90% intervals should hold about 50% and 90% of the outcomes."""
    xs = np.linspace(-60, 60, 4001)
    hits50 = hits90 = total = 0
    for seed in range(40):
        a = walk(LAST, 3300, 0.012, seed).close
        b = walk(LAST, 3300, 0.009, 1000 + seed).close
        cut = 3000
        cdf = models.spread_model(a[:cut], b[:cut], 10).cdf(xs)
        outcome = 100 * (a[cut + 9] / a[cut - 1] - b[cut + 9] / b[cut - 1])
        low50, high50, low90, high90 = (xs[np.searchsorted(cdf, p)] for p in (0.25, 0.75, 0.05, 0.95))
        hits50 += low50 <= outcome <= high50
        hits90 += low90 <= outcome <= high90
        total += 1
    assert 0.35 <= hits50 / total <= 0.65 and hits90 / total >= 0.8


def test_a_period_already_begun_shifts_the_spread_by_what_is_realized():
    a, b = walk(LAST, 1500, 0.01, 1).close, walk(LAST, 1500, 0.01, 2).close
    flat = models.spread_model(a, b, 5)
    moved = models.spread_model(a, b, 5, shift=3.0)
    assert moved.cdf(np.array([3.0]))[0] == pytest.approx(flat.cdf(np.array([0.0]))[0])


def test_spread_model_rejects_short_history():
    with pytest.raises(ModelError):
        models.spread_model(np.ones(100), np.ones(100), 10)


def test_level_model_centres_on_the_last_level_and_scales_with_the_horizon():
    level = 4.0 + np.cumsum(np.random.default_rng(5).normal(0, 0.05, 3000))
    short, long = models.level_model(level, 5), models.level_model(level, 20)
    last = np.array([level[-1]])
    assert short.cdf(last)[0] == pytest.approx(0.5, abs=0.08)
    assert long.info["scale"] > short.info["scale"] * 1.9


def test_level_model_in_logs_never_puts_mass_below_zero():
    level = 3.5 * np.exp(np.cumsum(np.random.default_rng(6).normal(0, 0.02, 800)))
    pred = models.level_model(level, 10, log=True)
    assert pred.cdf(np.array([0.0]))[0] < 0.01


def test_vix_max_cannot_fall_below_the_floor_already_seen():
    rng = np.random.default_rng(2)
    close = 16 * np.exp(np.cumsum(rng.normal(0, 0.04, 3000)))
    close = np.clip(close, 9, 80)
    high = close * 1.04
    pred = models.vix_max_model(close, high, gap=0, days=10, floor=30.0)
    assert pred.cdf(np.array([29.0]))[0] == 0.0
    assert pred.cdf(np.array([60.0]))[0] > 0.9


def test_vix_max_is_above_the_last_close_on_average():
    rng = np.random.default_rng(4)
    close = np.clip(16 * np.exp(np.cumsum(rng.normal(0, 0.04, 3000))), 9, 80)
    pred = models.vix_max_model(close, close * 1.04, gap=0, days=10)
    assert pred.info["median"] > close[-1]


def test_surprise_model_leans_on_the_pool_and_then_the_own_history():
    pool = np.random.default_rng(0).normal(0.04, 0.05, 400)
    none = models.surprise_model(2.0, pool, [])
    assert none.info["centre"] == pytest.approx(np.median(pool))
    always_beats = models.surprise_model(2.0, pool, [0.12, 0.12, 0.12, 0.12])
    assert np.median(pool) < always_beats.info["centre"] < 0.12
    x = np.array([2.0 * 1.04])
    assert none.cdf(x)[0] == pytest.approx(0.5, abs=0.07)


def test_surprise_model_needs_a_positive_consensus_and_a_pool():
    with pytest.raises(ModelError):
        models.surprise_model(-0.2, np.zeros(100), [])
    with pytest.raises(ModelError):
        models.surprise_model(1.0, np.zeros(5), [])


def test_widen_scales_the_spread():
    a, b = walk(LAST, 1500, 0.01, 1).close, walk(LAST, 1500, 0.01, 2).close
    x = np.array([4.0])
    narrow, wide = models.spread_model(a, b, 10), models.spread_model(a, b, 10, Params(widen=1.5))
    assert wide.cdf(x)[0] < narrow.cdf(x)[0]


def test_gaap_model_moves_the_centre_by_the_recent_gap_and_never_returns_the_raw_consensus():
    errors = np.random.default_rng(0).normal(0, 0.04, 200)
    own = [-0.10, -0.12, -0.08, -0.10]
    pred = models.gaap_model(2.0, own, errors, [])
    assert pred.info["centre"] == pytest.approx(-0.10)
    assert pred.cdf(np.array([2.0 * 0.90]))[0] == pytest.approx(0.5, abs=0.08)
    assert pred.cdf(np.array([2.0]))[0] > 0.97  # the adjusted figure itself is far out in the upper tail


def test_gaap_model_without_history_uses_the_wider_pooled_raw_surprises():
    raw = np.random.default_rng(1).normal(-0.05, 0.15, 300)
    pred = models.gaap_model(2.0, [], [], raw)
    assert pred.info["own_quarters"] == 0
    narrow = models.gaap_model(2.0, [-0.05], np.random.default_rng(2).normal(0, 0.03, 300), [])
    assert pred.cdf(np.array([2.0 * 1.2]))[0] < narrow.cdf(np.array([2.0 * 1.2]))[0]


def test_gaap_model_needs_enough_past_surprises():
    with pytest.raises(ModelError):
        models.gaap_model(2.0, [-0.1], [0.0] * 5, [])
    with pytest.raises(ModelError):
        models.gaap_model(-1.0, [-0.1], [0.0] * 50, [])


def test_the_calibrated_normals_are_centred_where_the_backtest_baseline_is():
    a, b = walk(LAST, 1500, 0.01, 1).close, walk(LAST, 1500, 0.01, 2).close
    spread = models.spread_normal(a, b, 10, shift=2.0)
    assert spread.cdf(np.array([2.0]))[0] == pytest.approx(0.5)
    level = np.cumsum(np.random.default_rng(3).normal(0, 0.05, 1200)) + 4.0
    lvl = models.level_normal(level, 10)
    assert lvl.cdf(np.array([level[-1]]))[0] == pytest.approx(0.5)
    close = np.clip(16 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.04, 2500))), 9, 80)
    vix = models.vix_normal(close, close * 1.04, 0, 10)
    assert vix.cdf(np.array([close[-1]]))[0] == pytest.approx(0.5)
    assert models.vix_normal(close, close * 1.04, 0, 10, floor=30.0).cdf(np.array([29.0]))[0] == 0.0
    eps = models.surprise_normal(2.0, np.random.default_rng(5).normal(0, 0.05, 100))
    assert eps.cdf(np.array([2.0]))[0] == pytest.approx(0.5)
    with pytest.raises(ModelError):
        models.surprise_normal(2.0, [0.1] * 5)
