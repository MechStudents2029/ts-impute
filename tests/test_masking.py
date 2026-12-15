import numpy as np
import pytest

from ts_impute import mask_gaps


def _series_with_natural_gaps(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    x[rng.random(n) < 0.05] = np.nan
    x[500:560] = np.nan
    return x


@pytest.mark.parametrize("gap_len", [1, 6, 24])
@pytest.mark.parametrize("seed", range(3))
def test_only_gap_points_change(gap_len, seed):
    x = _series_with_natural_gaps(seed=seed)
    xm, gap, starts = mask_gaps(x, gap_len, 10, np.random.default_rng(seed))
    # outside the artificial gaps, the series is bit-for-bit identical
    np.testing.assert_array_equal(xm[~gap], x[~gap])
    # every artificial gap point was really observed before masking
    assert not np.isnan(x[gap]).any()
    assert np.isnan(xm[gap]).all()
    assert gap.sum() == 10 * gap_len
    assert len(starts) == 10


def test_gaps_are_contiguous_bounded_and_disjoint():
    x = _series_with_natural_gaps()
    L, ctx = 6, 2
    xm, gap, starts = mask_gaps(x, L, 25, np.random.default_rng(3), context=ctx)
    for s in starts:
        assert gap[s : s + L].all()
        # context points on both sides are observed and still visible
        assert not np.isnan(xm[s - ctx : s]).any()
        assert not np.isnan(xm[s + L : s + L + ctx]).any()
    assert np.all(np.diff(starts) >= L + 2 * ctx)


def test_deterministic_given_seed():
    x = _series_with_natural_gaps()
    a = mask_gaps(x, 6, 10, np.random.default_rng(42))[2]
    b = mask_gaps(x, 6, 10, np.random.default_rng(42))[2]
    np.testing.assert_array_equal(a, b)


def test_raises_when_gaps_do_not_fit():
    x = np.arange(20, dtype=float)
    with pytest.raises(ValueError):
        mask_gaps(x, 6, 5, np.random.default_rng(0))


def test_input_not_mutated():
    x = np.arange(100, dtype=float)
    before = x.copy()
    mask_gaps(x, 3, 4, np.random.default_rng(0))
    np.testing.assert_array_equal(x, before)
