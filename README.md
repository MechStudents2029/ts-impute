# ts-impute

[![CI](https://github.com/MechStudents2029/ts-impute/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/ts-impute/actions/workflows/ci.yml)

**Missing-value imputation for time series, with an honest benchmark.**

Sensors drop out. Air-quality monitors go offline for maintenance, loggers
reboot, radios lose packets, batteries die overnight. Almost everything
downstream (forecasters, anomaly detectors, control loops, even a simple
daily average) wants a complete, evenly sampled series. So somebody has to
fill the holes, and the choice of filler quietly changes every number
computed afterwards.

This repo is for people who have to make that choice: data engineers
cleaning sensor feeds, researchers preprocessing environmental data, anyone
about to call `df.interpolate()` without knowing how wrong it gets as gaps
grow. It implements imputers from scratch, from classical baselines to
state-space smoothing and a small learned model, and scores all of them with
the same gap-masking protocol on real sensor data.

## Status (Day 1 of 4)

- [x] Baselines: mean, forward fill, seasonal naive (24 h), linear
      interpolation, natural cubic spline (from scratch, tridiagonal solve)
- [x] Gap-masking benchmark harness, MAE/RMSE by gap length
- [x] Real public dataset with downloader + checksum
- [ ] Day 2: Kalman smoothing (local-level / local-linear-trend + RTS smoother)
- [ ] Day 3: small learned imputer (NumPy / PyTorch CPU)
- [ ] Day 4: interactive browser demo

## Quick start

```bash
git clone https://github.com/MechStudents2029/ts-impute && cd ts-impute
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest -q
python -m ts_impute.benchmark          # downloads the data (~2 MB), writes results/
```

```python
import numpy as np
from ts_impute import linear_interpolation, spline_interpolation

x = np.array([1.0, np.nan, np.nan, 4.0, 5.0])
linear_interpolation(x)   # array([1., 2., 3., 4., 5.])
```

Every imputer takes a 1-D float array with `NaN` for missing values and
returns a filled copy. Observed values are never changed (this is tested).

## Dataset

**Beijing PM2.5** (UCI Machine Learning Repository, dataset 381, CC BY 4.0):
hourly readings from the US Embassy in Beijing, 2010-01-01 to 2014-12-31,
43,824 hours.

- `pm2.5` (µg/m³) has **real sensor dropouts: 2,067 hours (4.72%) missing**,
  some of them days long. This is the main benchmark series.
- `TEMP` (°C) is complete and strongly diurnal; it is used as a contrast case.

`ts_impute.data.download()` fetches
`https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip`
(no key, no login) and checks the CSV's SHA-256 before using it.

> Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H. and
> Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather
> impact, APEC and winter heating. *Proc. R. Soc. A* 471: 20150257.

## Methods

Notation: the series is $x_t$, $t = 0..T-1$. A gap is a run of missing
indices $a < t < b$ where $x_a$ and $x_b$ are observed.

**Mean.** $\hat x_t = \frac{1}{|O|}\sum_{s \in O} x_s$ over the observed set $O$.
Ignores time entirely; the floor any method should beat.

**Forward fill.** $\hat x_t = x_a$: hold the last observation.

**Seasonal naive (24 h).** $\hat x_t = \hat x_{t-24}$, applied left to right
so a gap longer than a day repeats the last available day. Falls back to
forward fill when no lag exists.

**Linear interpolation.**

$$\hat x_t = x_a + \frac{t-a}{b-a}\,(x_b - x_a), \qquad a < t < b.$$

Uses only the two observations bracketing the gap.

**Natural cubic spline.** A piecewise cubic $S$ through *all* observed
points $(t_i, x_{t_i})$, $i = 0..n$, that is twice continuously
differentiable, with the natural boundary condition $S''(t_0) = S''(t_n) = 0$.
Let $M_i = S''(t_i)$ and $h_i = t_{i+1} - t_i$. On $[t_i, t_{i+1}]$:

$$S(t) = M_i\frac{(t_{i+1}-t)^3}{6h_i} + M_{i+1}\frac{(t-t_i)^3}{6h_i}
+ \Big(\frac{y_i}{h_i} - \frac{M_i h_i}{6}\Big)(t_{i+1}-t)
+ \Big(\frac{y_{i+1}}{h_i} - \frac{M_{i+1} h_i}{6}\Big)(t-t_i).$$

Requiring $S'$ to be continuous at each interior knot gives, for
$i = 1..n-1$,

$$h_{i-1}M_{i-1} + 2(h_{i-1}+h_i)M_i + h_i M_{i+1}
= 6\left(\frac{y_{i+1}-y_i}{h_i} - \frac{y_i-y_{i-1}}{h_{i-1}}\right),$$

with $M_0 = M_n = 0$. This is a symmetric tridiagonal system that is strictly
diagonally dominant, so the Thomas algorithm (forward elimination, back
substitution, no pivoting) solves it stably in $O(n)$
(`ts_impute.spline.solve_tridiagonal`). The implementation is checked
against `scipy.interpolate.CubicSpline(bc_type="natural")` in the tests.

## Benchmark protocol

1. Start from the real series, natural gaps included.
2. For gap length $L \in \{1, 6, 24, 72\}$ hours and seed $\in \{0..4\}$,
   hide 40 contiguous gaps of length $L$. A gap is only placed where the
   window $[s-1, s+L+1)$ is fully observed, and windows never overlap, so
   every hidden point has a real ground-truth value and each artificial gap
   is bracketed by real observations. Nothing outside the hidden gaps is
   touched (tested bit-for-bit).
3. Run each imputer on the masked series (natural gaps still present).
4. Score MAE and RMSE **only on the hidden points**, pooled over all seeds:
   $5 \times 40 \times L$ points per cell (200 for $L=1$, 14,400 for $L=72$).

Reproduce with `python -m ts_impute.benchmark`; it writes
[`results/results.md`](results/results.md) and
[`results/results.csv`](results/results.csv). The full run took about 2 s
of wall time on a single CPU.

## Results (measured 2026-12-15)

Best per column in bold.

### PM2.5 (µg/m³)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 70.47 | 72.63 | 65.74 | 70.71 |
| forward_fill | 12.81 | 27.46 | 45.47 | 74.64 |
| seasonal_naive_24h | 66.31 | 73.55 | 69.03 | 86.43 |
| linear | **8.33** | **17.17** | **31.31** | **57.78** |
| cubic_spline | 8.68 | 20.20 | 62.73 | 196.13 |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 95.38 | 99.20 | 84.10 | 92.68 |
| forward_fill | 22.68 | 54.05 | 70.66 | 107.24 |
| seasonal_naive_24h | 88.63 | 108.33 | 100.08 | 121.04 |
| linear | 14.67 | **33.73** | **49.69** | **85.23** |
| cubic_spline | **14.44** | 34.62 | 114.29 | 451.66 |

### Temperature (°C)

MAE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 10.64 | 10.62 | 10.98 | 10.55 |
| forward_fill | 1.02 | 2.92 | 4.48 | 4.73 |
| seasonal_naive_24h | 2.17 | 2.58 | **2.47** | **3.08** |
| linear | **0.57** | **1.21** | 4.26 | 4.41 |
| cubic_spline | 0.73 | 1.47 | 5.86 | 12.65 |

RMSE

| method | L=1 | L=6 | L=24 | L=72 |
|---|---:|---:|---:|---:|
| mean | 12.24 | 12.22 | 12.77 | 12.30 |
| forward_fill | 1.48 | 3.96 | 5.76 | 6.04 |
| seasonal_naive_24h | 2.90 | 3.57 | **3.27** | **4.04** |
| linear | **0.85** | **1.67** | 5.53 | 5.62 |
| cubic_spline | 1.03 | 2.00 | 8.12 | 17.81 |

### What the numbers say

- **Linear interpolation is the baseline to beat.** It wins every PM2.5
  column on MAE and is best on temperature for gaps up to 6 h.
- **The cubic spline gets worse than doing nothing on long gaps.** For 72 h
  PM2.5 gaps its MAE (196.13) is 2.8x the global mean's (70.71); on 72 h
  temperature gaps (12.65 °C) it is also worse than the mean (10.55 °C). A
  smooth C² curve through noisy data near the gap edges swings far outside
  the data range when it has to bridge 72 unconstrained steps. It is only
  competitive at L=1 (best PM2.5 RMSE, 14.44 vs 14.67).
  The mechanism, with measured overshoot and negative-concentration counts,
  is worked out in [docs/spline-overshoot.md](docs/spline-overshoot.md).
- **Seasonality matters once a gap spans a cycle.** Temperature has a strong
  daily cycle, so repeating yesterday wins at 24 h and 72 h. PM2.5 is driven
  by multi-day pollution episodes rather than the clock, so the same trick is
  worse than the mean there.
- Long-gap errors for every method are large in absolute terms; none of
  these baselines model the dynamics inside a gap. That is the point of the
  Day 2 state-space model.

## Limitations

- One station, one pollutant and one weather variable. Results may not
  transfer to other sensors, sampling rates or missingness patterns.
- Artificial gaps are placed uniformly at random inside observed stretches.
  Real outages are not random (they cluster during maintenance and extreme
  episodes), so this protocol can be optimistic.
- Every method is univariate. Using the complete weather covariates (dew
  point, pressure, wind) to fill PM2.5 is left for later.
- The spline is global (one system over all ~41.8k observed points) with
  constant extrapolation at the series edges; the benchmark only scores
  interior gaps.
- 5 seeds x 40 gaps; no confidence intervals yet.

## Roadmap

- **Day 2:** Kalman filter + Rauch-Tung-Striebel smoother for local-level and
  local-linear-trend models, written from scratch, noise variances fitted by
  maximum likelihood. Gives uncertainty bands inside gaps, not just a line.
- **Day 3:** a small learned imputer (RNN or attention, NumPy or PyTorch on
  CPU) trained with the same masking procedure as a self-supervised task.
- **Day 4:** browser demo on Vercel: erase a chunk of a series and watch each
  method fill it.

## Layout

```
src/ts_impute/
  methods.py    mean, forward fill, seasonal naive, linear, spline imputers
  spline.py     Thomas algorithm + natural cubic spline
  masking.py    contiguous gap masking on observed stretches
  metrics.py    MAE / RMSE on hidden points
  data.py       UCI Beijing PM2.5 downloader + loader
  benchmark.py  protocol + CLI, writes results/
tests/          pytest suite (CI on Python 3.10 and 3.12)
```

## License

MIT. Dataset: CC BY 4.0, cite Liang et al. (2015) above.
