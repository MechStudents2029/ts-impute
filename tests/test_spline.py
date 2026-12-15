import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from ts_impute import NaturalCubicSpline, solve_tridiagonal, spline_interpolation


def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(1)
    m = 50
    lower = rng.uniform(0.1, 1, m - 1)
    upper = rng.uniform(0.1, 1, m - 1)
    diag = 3 + rng.uniform(0, 1, m)  # diagonally dominant
    rhs = rng.normal(size=m)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    np.testing.assert_allclose(
        solve_tridiagonal(lower, diag, upper, rhs), np.linalg.solve(A, rhs),
        rtol=1e-10, atol=1e-12,
    )


def test_thomas_single_equation():
    np.testing.assert_allclose(solve_tridiagonal([], [4.0], [], [2.0]), [0.5])


@pytest.mark.parametrize("seed", range(5))
def test_matches_scipy_natural_spline(seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.choice(np.arange(1000), size=40, replace=False)).astype(float)
    y = rng.normal(size=x.size)
    xq = np.linspace(x[0], x[-1], 2001)
    ours = NaturalCubicSpline(x, y)(xq)
    ref = CubicSpline(x, y, bc_type="natural")(xq)
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-9)


def test_second_derivatives_match_scipy():
    x = np.array([0.0, 1.0, 2.5, 4.0, 4.5, 7.0])
    y = np.array([1.0, -1.0, 0.5, 2.0, 0.0, 3.0])
    ref = CubicSpline(x, y, bc_type="natural")(x, 2)
    np.testing.assert_allclose(NaturalCubicSpline(x, y).M, ref, atol=1e-10)


def test_interpolates_knots():
    x = np.array([0.0, 2.0, 3.0, 10.0])
    y = np.array([5.0, -2.0, 1.0, 0.0])
    np.testing.assert_allclose(NaturalCubicSpline(x, y)(x), y, atol=1e-12)


def test_fourth_order_convergence_on_cubic_data():
    """A *natural* spline cannot reproduce a general cubic exactly: it forces
    S'' = 0 at both ends, while a cubic's S'' is linear and only vanishes
    everywhere if the cubic is a line. Away from the ends the boundary error
    decays quickly, so halving the knot spacing should cut the interior error
    by well over 4x.
    """
    f = lambda t: 0.01 * t**3 - 0.2 * t**2 + t
    errs = []
    for n in (20, 40, 80):
        x = np.linspace(0, 20, n + 1)
        s = NaturalCubicSpline(x, f(x))
        xq = np.linspace(5, 15, 1001)  # away from the boundary layer
        errs.append(np.max(np.abs(s(xq) - f(xq))))
    assert errs[1] < errs[0] / 4 and errs[2] < errs[1] / 4


def test_two_knots_is_a_line():
    s = NaturalCubicSpline([0.0, 4.0], [1.0, 9.0])
    np.testing.assert_allclose(s([0, 1, 2, 4]), [1, 3, 5, 9])


def test_constant_extrapolation():
    s = NaturalCubicSpline([0.0, 1.0, 2.0], [1.0, 3.0, 2.0])
    np.testing.assert_allclose(s([-5.0, 10.0]), [1.0, 2.0])


def test_spline_imputer_matches_scipy_on_gappy_series():
    rng = np.random.default_rng(7)
    y = rng.normal(size=300).cumsum()
    holes = rng.random(300) < 0.25
    holes[[0, 299]] = False
    y_m = y.copy()
    y_m[holes] = np.nan
    t = np.arange(300.0)
    ref = CubicSpline(t[~holes], y[~holes], bc_type="natural")(t)
    np.testing.assert_allclose(spline_interpolation(y_m), ref, atol=1e-9)


@pytest.mark.parametrize(
    "x,y",
    [([0.0], [1.0]), ([0.0, 0.0, 1.0], [1.0, 2.0, 3.0]), ([[0.0, 1.0]], [[1.0, 2.0]])],
)
def test_bad_inputs(x, y):
    with pytest.raises(ValueError):
        NaturalCubicSpline(x, y)
