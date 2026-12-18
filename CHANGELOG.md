# Changelog

All notable changes to this project. Versions follow semantic versioning.

## [0.4.0] - 2026-12-18

### Added
- Interactive browser demo (`web/`, deployed at https://ts-impute.vercel.app):
  pure TypeScript implementations of forward fill, linear interpolation,
  natural cubic spline, 7-state seasonal Kalman/RTS smoother (with 95%
  confidence band), and the trained 239,784-parameter masked-window MLP.
  Click-and-drag directly on the chart to erase any gap on six clean
  240 h held-out 2013–2014 TEMP and PM2.5 windows and compare live MAE/RMSE.
- `scripts/export_demo_data.py`: exports held-out 2013–2014 windows,
  2010–2012 fitted Kalman parameters, bit-exact base64 float32 MLP weights,
  `results/heldout.csv` context, and Python golden parity fixtures.
- `web/test/imputers.test.ts` (Vitest) and `tests/test_demo_export.py`
  (pytest): verify Python-to-TypeScript parity across 1 h, 6 h, 24 h and
  72 h gaps (worst-case diff <= 7.7e-11 for Kalman mean, <= 2.8e-14 for
  the learned MLP) and run `web` typecheck, tests, and build in CI.
- `docs/browser-demo.md`: export pipeline, weight sizes, and measured
  Python-to-TypeScript parity table.
- `docs/learned-imputer.md`: design of the learned imputer one choice at a
  time, derivation of the Brownian-bridge output scale, backward pass, and
  measured failure cases.
- `scripts/learned_error_analysis.py` and `results/error_analysis.md`:
  learned vs seasonal Kalman vs linear on the test years by distance to the
  gap edge, by season and per gap. Measured: on 72 h PM2.5 gaps the learned
  model has the lower gap MAE than the Kalman in 47% of gaps (54% on
  temperature); it is worse 1-3 h from the gap edge on both series and worse
  on winter (DJF) PM2.5 gaps (88.12 vs 84.02 µg/m³).
- `tests/test_readme_numbers.py`: every number in the README result tables
  must equal the results CSVs (rounded), and bold cells must be the best.
- `tests/test_learned_limits.py`: a zero output layer gives exactly linear
  interpolation inside a window; the correction next to an observation is
  bounded by the bridge scale.

### Fixed
- README / docs no longer claim that outages longer than the window fall
  back to linear interpolation: they are filled by one-sided windows
  (learned extrapolation from the nearest edge); only points with no usable
  window fall back. The "untrained network is exactly linear interpolation"
  statement is now qualified (exact inside a window, close on a long
  series because of edge windows).


## [0.3.0] - 2026-12-17

### Added
- `ts_impute.learned`: masked-window MLP imputer written from scratch in
  NumPy (`LearnedImputer`, `WindowMLP`).
  - One-week windows standardised by their own observed mean/std; inputs
    are values, observed mask, window-local linear interpolation and
    hour-of-day harmonics; two tanh layers of 256; 239,784 parameters.
  - Output is a correction to linear interpolation scaled by the
    Brownian-bridge factor sqrt(d1 d2 / (d1 + d2)), so it is zero at
    observed points by construction.
  - Self-supervised masked-MSE loss on hidden gaps, weighted 1/L per gap;
    hand-written backward pass; Adam with cosine decay; best-validation
    checkpoint; `save`/`load` (float32 `.npz`).
  - Inference tiles the series with overlapping windows and Hann-weighted
    averaging; falls back to linear interpolation where no window is usable.
- `ts_impute.heldout` (`ts-impute-heldout`): year-based split (train
  2010-2011, validation 2012, test 2013-2014) and the Day 1-2 gap-masking
  protocol on the test years, with linear, seasonal naive and the seasonal
  Kalman re-run on the same masks; parallel workers. Writes
  `results/heldout.{md,csv}`, `results/heldout_training.json` and the trained
  weights.
- 15 tests: finite-difference gradient check of every parameter, loss
  ignores unhidden points, bridge-scale closed form, scale/shift invariance
  of the inputs, observed values untouched / no NaNs, beats linear on a
  synthetic daily cycle, fallbacks, determinism for a seed, save/load,
  disjoint split, training never reads the validation or test segment.
- README: model, loss and backprop derivation; held-out results; tuning
  disclosure.

### Measured (2026-12-17, held-out test years 2013-2014)
- Temperature, MAE: learned 1.85 / 2.29 °C at 24 / 72 h vs seasonal Kalman
  2.07 / 2.38 and seasonal naive 2.73 / 3.16 (learned best).
- PM2.5, 72 h: learned MAE 55.89 vs seasonal Kalman 55.50 and linear 56.71
  µg/m³ (learned loses to the Kalman on MAE); RMSE 80.48 vs 83.81 / 85.99
  (learned best).
- 1 h and 6 h gaps: the learned model is worse than linear interpolation on
  both series (PM2.5 1 h MAE 8.19 vs 7.85; temperature 0.78 vs 0.62).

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

[Unreleased]: https://github.com/MechStudents2029/ts-impute/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/MechStudents2029/ts-impute/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/MechStudents2029/ts-impute/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MechStudents2029/ts-impute/releases/tag/v0.1.0
