Test years 2013-2014 (index 26304 onwards), seeds 0-4 x 40 gaps, same masks as `python -m ts_impute.heldout`.

### `pm2.5`, 24 h gaps

MAE by distance to the nearest observed point (hours)

| method | 1-3 | 4-12 |
|---|---:|---:|
| linear | 21.49 | 44.58 |
| kalman_seasonal_24h | 21.39 | 43.77 |
| learned_mlp | 22.44 | 43.70 |

MAE by season of the gap (number of gaps in brackets)

| method | DJF (46) | MAM (46) | JJA (54) | SON (54) |
|---|---:|---:|---:|---:|
| linear | 60.57 | 28.53 | 26.41 | 41.42 |
| kalman_seasonal_24h | 61.37 | 29.04 | 25.53 | 38.84 |
| learned_mlp | 60.33 | 28.71 | 26.47 | 39.84 |

Per-gap head-to-head over 200 gaps: learned has the lower gap MAE in 52% of gaps vs the seasonal Kalman and 54% vs linear.

### `pm2.5`, 72 h gaps

MAE by distance to the nearest observed point (hours)

| method | 1-3 | 4-12 | 13-24 | 25-36 |
|---|---:|---:|---:|---:|
| linear | 19.04 | 45.86 | 60.17 | 70.81 |
| kalman_seasonal_24h | 19.05 | 44.10 | 58.79 | 69.88 |
| learned_mlp | 20.03 | 44.59 | 59.73 | 69.49 |

MAE by season of the gap (number of gaps in brackets)

| method | DJF (49) | MAM (47) | JJA (58) | SON (46) |
|---|---:|---:|---:|---:|
| linear | 86.65 | 42.49 | 34.94 | 66.81 |
| kalman_seasonal_24h | 84.02 | 41.68 | 34.75 | 65.41 |
| learned_mlp | 88.12 | 42.53 | 35.61 | 60.78 |

Per-gap head-to-head over 200 gaps: learned has the lower gap MAE in 47% of gaps vs the seasonal Kalman and 53% vs linear.

### `TEMP`, 24 h gaps

MAE by distance to the nearest observed point (hours)

| method | 1-3 | 4-12 |
|---|---:|---:|
| linear | 1.81 | 5.13 |
| kalman_seasonal_24h | 1.19 | 2.36 |
| learned_mlp | 1.25 | 2.05 |

MAE by season of the gap (number of gaps in brackets)

| method | DJF (51) | MAM (47) | JJA (49) | SON (53) |
|---|---:|---:|---:|---:|
| linear | 4.10 | 5.64 | 3.48 | 4.07 |
| kalman_seasonal_24h | 2.19 | 2.08 | 1.76 | 2.21 |
| learned_mlp | 2.03 | 1.97 | 1.56 | 1.84 |

Per-gap head-to-head over 200 gaps: learned has the lower gap MAE in 58% of gaps vs the seasonal Kalman and 90% vs linear.

### `TEMP`, 72 h gaps

MAE by distance to the nearest observed point (hours)

| method | 1-3 | 4-12 | 13-24 | 25-36 |
|---|---:|---:|---:|---:|
| linear | 1.70 | 5.00 | 4.51 | 4.75 |
| kalman_seasonal_24h | 1.18 | 2.34 | 2.53 | 2.57 |
| learned_mlp | 1.36 | 2.18 | 2.40 | 2.49 |

MAE by season of the gap (number of gaps in brackets)

| method | DJF (47) | MAM (46) | JJA (42) | SON (65) |
|---|---:|---:|---:|---:|
| linear | 3.85 | 5.50 | 4.10 | 4.46 |
| kalman_seasonal_24h | 2.43 | 2.70 | 2.31 | 2.17 |
| learned_mlp | 2.35 | 2.54 | 2.12 | 2.17 |

Per-gap head-to-head over 200 gaps: learned has the lower gap MAE in 54% of gaps vs the seasonal Kalman and 95% vs linear.
