"""ts-impute: missing-value imputation for time series.

Day 1: classical baselines and a gap-masking benchmark harness.
"""

from .methods import (
    METHODS,
    forward_fill,
    linear_interpolation,
    mean_fill,
    seasonal_naive,
    spline_interpolation,
)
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
    "NaturalCubicSpline",
    "solve_tridiagonal",
    "mask_gaps",
    "mae",
    "rmse",
]

__version__ = "0.1.0"
