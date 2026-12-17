Held-out test years 2013-2014. Learned model trained on 2010-2011, checkpoint chosen on 2012. Gap lengths [1, 6, 24, 72] h, 5 seeds x 40 gaps per (series, gap length). Best per column in bold.

### `pm2.5` test years 2013-2014 (17520 hourly points, 1.03% naturally missing)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| linear | **7.85** | **13.25** | 38.81 | 56.71 |
| seasonal_naive_24h | 68.19 | 75.41 | 68.48 | 90.11 |
| kalman_seasonal_24h | 7.92 | 13.46 | **38.18** | **55.50** |
| learned_mlp | 8.19 | 14.28 | 38.38 | 55.89 |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| linear | **13.31** | 22.33 | 66.30 | 85.99 |
| seasonal_naive_24h | 91.95 | 113.71 | 99.74 | 128.43 |
| kalman_seasonal_24h | 13.33 | **22.31** | **63.30** | 83.81 |
| learned_mlp | 13.58 | 22.71 | 63.31 | **80.48** |

### `TEMP` test years 2013-2014 (17520 hourly points, 0.00% naturally missing)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| linear | **0.62** | 1.37 | 4.30 | 4.48 |
| seasonal_naive_24h | 2.54 | 2.39 | 2.73 | 3.16 |
| kalman_seasonal_24h | 0.63 | **1.01** | 2.07 | 2.38 |
| learned_mlp | 0.78 | 1.08 | **1.85** | **2.29** |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| linear | 0.87 | 1.84 | 5.67 | 5.73 |
| seasonal_naive_24h | 3.24 | 3.17 | 3.57 | 4.12 |
| kalman_seasonal_24h | **0.87** | **1.31** | 2.75 | 3.08 |
| learned_mlp | 1.02 | 1.40 | **2.42** | **2.95** |
