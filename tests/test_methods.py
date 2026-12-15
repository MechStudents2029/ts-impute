import numpy as np
import pytest

from ts_impute import (
    METHODS,
    forward_fill,
    linear_interpolation,
    mean_fill,
    seasonal_naive,
    spline_interpolation,
)


def _holey(n=200, seed=0, frac=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n).cumsum()
    holes = rng.random(n) < frac
    holes[0] = holes[-1] = False
    y = x.copy()
    y[holes] = np.nan
    return x, y, holes


@pytest.mark.parametrize("name", list(METHODS))
def test_observed_untouched_and_no_nans(name):
    _, y, holes = _holey()
    out = METHODS[name](y)
    assert not np.isnan(out).any()
    np.testing.assert_array_equal(out[~holes], y[~holes])
    assert np.isnan(y[holes]).all()  # input not mutated


def test_linear_recovers_linear_signal_exactly():
    t = np.arange(500, dtype=float)
    x = 3.5 - 0.25 * t
    y = x.copy()
    y[[3, 4, 5, 100, 250, 251, 252, 253, 400]] = np.nan
    y[10:90] = np.nan  # one long gap
    np.testing.assert_allclose(linear_interpolation(y), x, atol=1e-12)


def test_linear_edges_use_nearest_observation():
    y = np.array([np.nan, np.nan, 2.0, np.nan, 4.0, np.nan])
    np.testing.assert_allclose(linear_interpolation(y), [2, 2, 2, 3, 4, 4])


def test_forward_fill():
    y = np.array([np.nan, 1.0, np.nan, np.nan, 5.0, np.nan])
    np.testing.assert_array_equal(forward_fill(y), [1, 1, 1, 1, 5, 5])


def test_mean_fill():
    y = np.array([1.0, np.nan, 3.0, np.nan])
    np.testing.assert_array_equal(mean_fill(y), [1, 2, 3, 2])


def test_seasonal_naive_recovers_periodic_signal():
    t = np.arange(24 * 10)
    x = np.sin(2 * np.pi * t / 24)
    y = x.copy()
    y[50:120] = np.nan  # longer than one period: uses its own fills
    np.testing.assert_allclose(seasonal_naive(y, period=24), x, atol=1e-12)


def test_seasonal_naive_falls_back_to_ffill_without_lag():
    y = np.array([1.0, np.nan, np.nan, 4.0])
    np.testing.assert_array_equal(seasonal_naive(y, period=24), [1, 1, 1, 4])


def test_spline_recovers_linear_signal():
    t = np.arange(300, dtype=float)
    x = 2.0 * t + 7.0
    y = x.copy()
    y[40:80] = np.nan
    y[200] = np.nan
    np.testing.assert_allclose(spline_interpolation(y), x, atol=1e-9)


def test_all_nan_raises():
    with pytest.raises(ValueError):
        linear_interpolation(np.full(5, np.nan))


def test_requires_1d():
    with pytest.raises(ValueError):
        forward_fill(np.zeros((3, 3)))
