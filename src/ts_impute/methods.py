"""Baseline imputers.

Every imputer takes a 1-D float array where missing values are NaN and returns
a new array of the same shape with no NaNs (as long as at least one value is
observed). Observed values are never modified.
"""

from __future__ import annotations

import numpy as np

from .spline import NaturalCubicSpline


def _check(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("expected a 1-D series")
    obs = ~np.isnan(x)
    if not obs.any():
        raise ValueError("series has no observed values")
    return x, obs


def forward_fill(x):
    """Carry the last observation forward (leading NaNs: back-filled)."""
    x, obs = _check(x)
    idx = np.where(obs, np.arange(x.shape[0]), 0)
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    first = np.argmax(obs)
    out[:first] = x[first]
    return out


def linear_interpolation(x):
    """Straight line between the observations either side of each gap.

    x_hat(t) = x(a) + (t - a) / (b - a) * (x(b) - x(a)),  a < t < b.
    Edges are filled with the nearest observation.
    """
    x, obs = _check(x)
    t = np.arange(x.shape[0], dtype=float)
    out = x.copy()
    out[~obs] = np.interp(t[~obs], t[obs], x[obs])
    return out


def spline_interpolation(x):
    """Natural cubic spline through *all* observed points (from scratch)."""
    x, obs = _check(x)
    if obs.sum() < 2:
        return forward_fill(x)
    t = np.arange(x.shape[0], dtype=float)
    spline = NaturalCubicSpline(t[obs], x[obs])
    out = x.copy()
    out[~obs] = spline(t[~obs])
    return out


def mean_fill(x):
    """Replace every missing value with the mean of the observed values."""
    x, obs = _check(x)
    out = x.copy()
    out[~obs] = x[obs].mean()
    return out


def seasonal_naive(x, period=24):
    """x_hat(t) = x(t - period), applied left to right so long gaps repeat the
    last available cycle. Falls back to forward fill where no lag exists."""
    x, obs = _check(x)
    out = x.copy()
    ff = forward_fill(x)
    for t in np.flatnonzero(~obs):
        if t >= period and not np.isnan(out[t - period]):
            out[t] = out[t - period]
        else:
            out[t] = ff[t]
    return out


METHODS = {
    "mean": mean_fill,
    "forward_fill": forward_fill,
    "seasonal_naive_24h": seasonal_naive,
    "linear": linear_interpolation,
    "cubic_spline": spline_interpolation,
}
