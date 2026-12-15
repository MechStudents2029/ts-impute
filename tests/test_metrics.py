import numpy as np
import pytest

from ts_impute import mae, rmse


def test_hand_computed():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([2.0, 2.0, 1.0, 4.0])  # errors 1, 0, -2, 0
    assert mae(y, p) == pytest.approx(0.75)
    assert rmse(y, p) == pytest.approx(np.sqrt(5 / 4))


def test_mask_restricts_scoring():
    y = np.array([0.0, 10.0, 0.0])
    p = np.array([0.0, 7.0, 100.0])
    m = np.array([False, True, False])
    assert mae(y, p, m) == pytest.approx(3.0)
    assert rmse(y, p, m) == pytest.approx(3.0)


def test_rmse_at_least_mae():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=100), rng.normal(size=100)
    assert rmse(y, p) >= mae(y, p)


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        mae([1.0], [1.0], [False])
