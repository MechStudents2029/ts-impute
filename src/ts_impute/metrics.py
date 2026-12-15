"""Error metrics evaluated only on the artificially hidden points."""

from __future__ import annotations

import numpy as np


def _pair(y_true, y_pred, mask):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        y_true, y_pred = y_true[mask], y_pred[mask]
    if y_true.size == 0:
        raise ValueError("no points to score")
    return y_true, y_pred


def mae(y_true, y_pred, mask=None):
    """Mean absolute error: mean |y - y_hat|."""
    a, b = _pair(y_true, y_pred, mask)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true, y_pred, mask=None):
    """Root mean squared error: sqrt(mean (y - y_hat)^2)."""
    a, b = _pair(y_true, y_pred, mask)
    return float(np.sqrt(np.mean((a - b) ** 2)))
