# Changelog

All notable changes to this project. Versions follow semantic versioning.

## [Unreleased]

- Day 3: small learned imputer.

## [0.2.0] - 2026-12-16

### Added
- `ts_impute.kalman`: linear-Gaussian state-space models with scalar
  observations, written from scratch in NumPy.
  - Models: `local_level`, `local_linear_trend`, `seasonal_level`
    (level + trigonometric 24 h seasonal, 3 harmonics).
  - `kalman_filter` that skips the update step on missing observations;
    `rts_smoother` (Rauch-Tung-Striebel).
  - `fit`: noise variances by maximum likelihood (prediction-error
    decomposition over observed steps only) with a from-scratch
    Nelder-Mead.
  - `kalman_smooth` returns the smoothed fill and its standard deviation.
  - Imputers `kalman_local_level`, `kalman_local_linear_trend`,
    `kalman_seasonal` and `kalman_local_level_log` (log1p scale, median fill).
- Benchmark runs the four Kalman imputers next to the Day 1 baselines;
  `--methods` flag; log-scale models are skipped on series with negative
  values.
- 31 tests: dense brute-force posterior and likelihood match the
  filter/smoother with and without missing values, closed-form local-level
  steady state, variance growth over gaps, smoother never less certain than
  the filter, MLE recovery and finite-difference optimality, no leakage of
  hidden values.
- README: derivation of predict/update and RTS equations, likelihood,
  results and limitations.

### Measured (2026-12-16)
- Temperature, 72 h gaps, MAE: Kalman level + 24 h seasonal 2.37, seasonal
  naive 3.08, linear 4.41, local linear trend 9.06 °C.
- PM2.5, 72 h gaps, MAE: Kalman level + 24 h seasonal 56.67, linear 57.78,
  Kalman local level 57.78 (ML fit drives observation noise to ~0, which
  reduces it to linear interpolation), log-scale local level 57.84 µg/m³.

## [0.1.0] - 2026-12-15

### Added
- Imputers: `mean_fill`, `forward_fill`, `seasonal_naive` (24 h),
  `linear_interpolation`, `spline_interpolation` (natural cubic spline).
- `NaturalCubicSpline` and `solve_tridiagonal` (Thomas algorithm), written
  from scratch and checked against SciPy's natural `CubicSpline`.
- `mask_gaps`: hides contiguous gaps only inside observed stretches, with
  observed context on both sides.
- `mae` / `rmse` scored on hidden points only.
- Benchmark CLI `python -m ts_impute.benchmark` (gap lengths 1/6/24/72 h,
  5 seeds x 40 gaps), writing `results/results.{md,csv}`.
- Checksum-verified downloader + loader for the UCI Beijing PM2.5 dataset.
- `scripts/spline_overshoot.py` and `docs/spline-overshoot.md`: measured
  overshoot of the spline on long gaps and the closed-form midpoint bump
  $-h^2 (M_a + M_b) / 16$.
- Offline tests for the data loader/downloader.
- CI on Python 3.10 and 3.12.

### Measured (2026-12-15)
- PM2.5, 72 h gaps, MAE: linear 57.78, mean 70.71, forward fill 74.64,
  seasonal naive 86.43, cubic spline 196.13 µg/m³.
- Temperature, 72 h gaps, MAE: seasonal naive 3.08, linear 4.41 °C.

[Unreleased]: https://github.com/MechStudents2029/ts-impute/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/MechStudents2029/ts-impute/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MechStudents2029/ts-impute/releases/tag/v0.1.0
