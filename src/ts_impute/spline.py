"""Natural cubic spline implemented from scratch.

Given knots x_0 < x_1 < ... < x_n with values y_i, the spline S is a cubic on
each interval [x_i, x_{i+1}], is C^2 everywhere, and satisfies the *natural*
boundary condition S''(x_0) = S''(x_n) = 0.

Writing M_i = S''(x_i) and h_i = x_{i+1} - x_i, continuity of S' at the
interior knots gives, for i = 1..n-1,

    h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1}
        = 6 * [ (y_{i+1} - y_i) / h_i - (y_i - y_{i-1}) / h_{i-1} ]

with M_0 = M_n = 0. That is a symmetric, strictly diagonally dominant
tridiagonal system, solved in O(n) with the Thomas algorithm.
"""

from __future__ import annotations

import numpy as np


def solve_tridiagonal(lower, diag, upper, rhs):
    """Solve a tridiagonal system with the Thomas algorithm.

    Parameters
    ----------
    lower : (m-1,) sub-diagonal  (a_1..a_{m-1})
    diag  : (m,)   main diagonal (b_0..b_{m-1})
    upper : (m-1,) super-diagonal (c_0..c_{m-2})
    rhs   : (m,)   right-hand side

    No pivoting: safe for diagonally dominant systems like the spline one.
    """
    a = np.asarray(lower, dtype=float)
    b = np.asarray(diag, dtype=float)
    c = np.asarray(upper, dtype=float)
    d = np.asarray(rhs, dtype=float)
    m = b.shape[0]
    if m == 0:
        return np.empty(0)
    if a.shape[0] != m - 1 or c.shape[0] != m - 1 or d.shape[0] != m:
        raise ValueError("inconsistent tridiagonal shapes")

    cp = np.empty(max(m - 1, 0))
    dp = np.empty(m)
    denom = b[0]
    if m > 1:
        cp[0] = c[0] / denom
    dp[0] = d[0] / denom
    for i in range(1, m):
        denom = b[i] - a[i - 1] * cp[i - 1]
        if i < m - 1:
            cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

    x = np.empty(m)
    x[-1] = dp[-1]
    for i in range(m - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class NaturalCubicSpline:
    """Natural cubic spline through (x, y). Constant extrapolation outside."""

    def __init__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError("x and y must be 1-D arrays of the same length")
        if x.shape[0] < 2:
            raise ValueError("need at least two knots")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing")
        self.x = x
        self.y = y
        self.M = self._second_derivatives(x, y)

    @staticmethod
    def _second_derivatives(x, y):
        n = x.shape[0] - 1
        M = np.zeros(n + 1)
        if n < 2:  # two knots -> straight line
            return M
        h = np.diff(x)
        slope = np.diff(y) / h
        rhs = 6.0 * (slope[1:] - slope[:-1])
        diag = 2.0 * (h[:-1] + h[1:])
        off = h[1:-1]
        M[1:-1] = solve_tridiagonal(off, diag, off, rhs)
        return M

    def __call__(self, xq):
        xq = np.asarray(xq, dtype=float)
        x, y, M = self.x, self.y, self.M
        i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.shape[0] - 2)
        h = x[i + 1] - x[i]
        left = x[i + 1] - xq
        right = xq - x[i]
        out = (
            M[i] * left**3 / (6 * h)
            + M[i + 1] * right**3 / (6 * h)
            + (y[i] / h - M[i] * h / 6) * left
            + (y[i + 1] / h - M[i + 1] * h / 6) * right
        )
        out = np.where(xq < x[0], y[0], out)
        out = np.where(xq > x[-1], y[-1], out)
        return out
