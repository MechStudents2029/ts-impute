# Are the smoother's error bars honest?

Unlike linear interpolation, the Kalman/RTS smoother returns a standard
deviation with every fill (`kalman_smooth(x, kind)` → `mean, std`). This
note checks whether those bands mean what they say: a 95% band should
contain the hidden truth about 95% of the time.

## Method

`scripts/band_coverage.py` uses the benchmark's masks (same seeds 0-4,
40 gaps per seed, so $5 \times 40 \times L$ hidden points per row). For each
masked series it fits the model by maximum likelihood, smooths, and forms
the predictive standard deviation of a new reading,

$$s_t = \sqrt{Z P_{t|n} Z^\top + H},$$

then counts hidden points with $|x_t - \hat x_t| \le z\, s_t$ for
$z = 0.674, 1.282, 1.960$ (nominal 50%, 80%, 95%). The log variant's band is
symmetric on the $\log(1+x)$ scale and mapped back. Measured 2026-12-16:

```bash
python scripts/band_coverage.py --data-dir data
```

## Results

| series | model | L | n | 50% | 80% | 95% | median 95% width |
|---|---|---:|---:|---:|---:|---:|---:|
| pm2.5 | local_level | 6 | 1200 | 72.9% | 87.1% | 92.4% | 103.26 |
| pm2.5 | local_level | 24 | 4800 | 65.2% | 84.8% | 93.7% | 188.54 |
| pm2.5 | local_level | 72 | 14400 | 60.6% | 82.4% | 92.0% | 321.60 |
| pm2.5 | local_level_log | 6 | 1200 | 64.8% | 85.4% | 94.8% | 81.80 |
| pm2.5 | local_level_log | 24 | 4800 | 57.7% | 81.1% | 92.7% | 163.31 |
| pm2.5 | local_level_log | 72 | 14400 | 53.6% | 81.4% | 93.5% | 387.89 |
| pm2.5 | seasonal_level | 6 | 1200 | 71.8% | 86.8% | 93.2% | 102.51 |
| pm2.5 | seasonal_level | 24 | 4800 | 65.1% | 86.4% | 94.6% | 187.41 |
| pm2.5 | seasonal_level | 72 | 14400 | 60.3% | 83.0% | 92.3% | 317.44 |
| TEMP | local_level | 6 | 1200 | 60.3% | 84.0% | 94.3% | 7.23 |
| TEMP | local_level | 24 | 4800 | 32.9% | 56.1% | 76.8% | 13.23 |
| TEMP | local_level | 72 | 14400 | 48.2% | 75.4% | 91.2% | 22.42 |
| TEMP | seasonal_level | 6 | 1200 | 55.3% | 83.0% | 94.7% | 5.49 |
| TEMP | seasonal_level | 24 | 4800 | 53.4% | 80.2% | 94.0% | 9.83 |
| TEMP | seasonal_level | 72 | 14400 | 61.7% | 88.1% | 97.2% | 16.36 |

Widths are in µg/m³ for PM2.5 and °C for temperature.

## What the numbers say

- **Temperature with the seasonal model is close to calibrated.** The 95%
  band covers 94.7%, 94.0% and 97.2% of hidden points at 6, 24 and 72 h,
  and the 80% band 83.0%, 80.2% and 88.1%. Slightly conservative at 72 h,
  while still narrower than the local level's band (median 95% width
  16.36 vs 22.42 °C).
- **A misspecified model gives confidently wrong bands.** The local level
  on temperature covers only 76.8% at the nominal 95% for 24 h gaps (32.9%
  at nominal 50%). A 24 h gap starts and ends at the same hour, so the
  random-walk bridge is nearly flat and the variance it implies says
  nothing about the day/night swing it misses. At 72 h the bridge variance
  has grown enough (it scales with the gap length) to cover 91.2% again,
  for the wrong reason. Low error at L=1 does not mean the error bars are
  right at L=24.
- **PM2.5 errors are heavy-tailed, so one Gaussian band is too wide in the
  middle and too narrow in the tails.** With the plain local level the 50%
  band holds 61-73% of points but the 95% band only 92.0-93.7%: most
  hidden hours sit close to the bridge, and a few pollution spikes inside
  gaps sit far outside it.
- **The log scale fixes the shape, not the tails.** On $\log(1+x)$ the 50%
  band covers 54-65%, closer to nominal, and the 95% band 92.7-94.8%. The
  bands also become asymmetric on the original scale (wider above than
  below), which matches a concentration that can spike up but not below
  zero. At 72 h the median 95% width is 388 µg/m³ vs 322 for the plain
  model, so the honesty costs sharpness.

## Takeaways

1. Check coverage per gap length, not pooled: the same model can be
   calibrated at 6 h and badly overconfident at 24 h.
2. The seasonal component matters as much for the error bars as for the
   point fill on clock-driven series.
3. For heavy-tailed series, Gaussian state-space bands are a lower bound on
   real uncertainty at the 95% level. A Student-t observation model or
   conformal calibration on masked gaps (as the benchmark already does for
   error) would be the next step.
