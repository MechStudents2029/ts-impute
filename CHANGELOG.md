# Changelog

All notable changes to this project. Versions follow semantic versioning.

## [Unreleased]

- Day 2: Kalman filter + RTS smoother (local-level, local-linear-trend).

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

[Unreleased]: https://github.com/MechStudents2029/ts-impute/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MechStudents2029/ts-impute/releases/tag/v0.1.0
