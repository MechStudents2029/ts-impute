"""ts-impute: missing-value imputation for time series.

Day 1: classical baselines and a gap-masking benchmark harness.
Day 2: Kalman filter + RTS smoother imputers (local level, local linear
trend, level + 24 h seasonal) with noise variances fitted by maximum
likelihood.
Day 3: a small learned imputer (masked-window MLP, NumPy, hand-written
backprop) trained self-supervised on early years and scored on held-out
later years.
"""

from .methods import (
    METHODS,
    forward_fill,
    linear_interpolation,
    mean_fill,
    seasonal_naive,
    spline_interpolation,
)
from .kalman import (
    KALMAN_METHODS,
    kalman_filter,
    kalman_local_level,
    kalman_local_level_log,
    kalman_local_linear_trend,
    kalman_seasonal,
    kalman_smooth,
    local_level,
    local_linear_trend,
    rts_smoother,
    seasonal_level,
)
from .learned import LearnedImputer, WindowMLP
from .spline import NaturalCubicSpline, solve_tridiagonal
from .masking import mask_gaps
from .metrics import mae, rmse

__all__ = [
    "METHODS",
    "forward_fill",
    "linear_interpolation",
    "mean_fill",
    "seasonal_naive",
    "spline_interpolation",
    "KALMAN_METHODS",
    "kalman_filter",
    "kalman_local_level",
    "kalman_local_level_log",
    "kalman_local_linear_trend",
    "kalman_seasonal",
    "kalman_smooth",
    "local_level",
    "local_linear_trend",
    "rts_smoother",
    "seasonal_level",
    "LearnedImputer",
    "WindowMLP",
    "NaturalCubicSpline",
    "solve_tridiagonal",
    "mask_gaps",
    "mae",
    "rmse",
]

__version__ = "0.3.0"
