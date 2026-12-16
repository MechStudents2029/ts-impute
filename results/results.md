Gap lengths [1, 6, 24, 72] h, 5 seeds x 40 gaps per (series, gap length). Best per column in bold.

### `pm2.5` (43824 hourly points, 4.72% naturally missing)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 70.47 | 72.63 | 65.74 | 70.71 |
| forward_fill | 12.81 | 27.46 | 45.47 | 74.64 |
| seasonal_naive_24h | 66.31 | 73.55 | 69.03 | 86.43 |
| linear | 8.33 | 17.17 | 31.31 | 57.78 |
| cubic_spline | 8.68 | 20.20 | 62.73 | 196.13 |
| kalman_local_level | 8.33 | 17.17 | 31.31 | 57.78 |
| kalman_local_linear_trend | 8.33 | 17.17 | 31.31 | 57.82 |
| kalman_seasonal_24h | **8.32** | 16.95 | **30.74** | **56.67** |
| kalman_local_level_log | 8.55 | **16.63** | 31.15 | 57.84 |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 95.38 | 99.20 | 84.10 | 92.68 |
| forward_fill | 22.68 | 54.05 | 70.66 | 107.24 |
| seasonal_naive_24h | 88.63 | 108.33 | 100.08 | 121.04 |
| linear | 14.67 | 33.73 | 49.69 | 85.23 |
| cubic_spline | **14.44** | 34.62 | 114.29 | 451.66 |
| kalman_local_level | 14.67 | 33.73 | 49.69 | 85.23 |
| kalman_local_linear_trend | 14.67 | 33.73 | 49.69 | 85.28 |
| kalman_seasonal_24h | 14.71 | **32.68** | **46.48** | **82.85** |
| kalman_local_level_log | 16.29 | 33.54 | 50.30 | 87.34 |

### `TEMP` (43824 hourly points, 0.00% naturally missing)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 10.64 | 10.62 | 10.98 | 10.55 |
| forward_fill | 1.02 | 2.92 | 4.48 | 4.73 |
| seasonal_naive_24h | 2.17 | 2.58 | 2.47 | 3.08 |
| linear | **0.57** | 1.21 | 4.26 | 4.41 |
| cubic_spline | 0.73 | 1.47 | 5.86 | 12.65 |
| kalman_local_level | 0.57 | 1.21 | 4.26 | 4.41 |
| kalman_local_linear_trend | 0.59 | 1.05 | 5.55 | 9.06 |
| kalman_seasonal_24h | 0.59 | **1.03** | **1.84** | **2.37** |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 12.24 | 12.22 | 12.77 | 12.30 |
| forward_fill | 1.48 | 3.96 | 5.76 | 6.04 |
| seasonal_naive_24h | 2.90 | 3.57 | 3.27 | 4.04 |
| linear | 0.85 | 1.67 | 5.53 | 5.62 |
| cubic_spline | 1.03 | 2.00 | 8.12 | 17.81 |
| kalman_local_level | 0.85 | 1.67 | 5.53 | 5.62 |
| kalman_local_linear_trend | 0.84 | 1.43 | 7.47 | 11.79 |
| kalman_seasonal_24h | **0.84** | **1.35** | **2.43** | **3.10** |
