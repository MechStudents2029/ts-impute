# ts-impute

[![CI](https://github.com/MechStudents2029/ts-impute/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/ts-impute/actions/workflows/ci.yml)

**[Live interactive demo → ts-impute.vercel.app](https://ts-impute.vercel.app)**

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

## Status (Day 4 of 4)

- [x] Baselines: mean, forward fill, seasonal naive (24 h), linear
      interpolation, natural cubic spline (from scratch, tridiagonal solve)
- [x] Gap-masking benchmark harness, MAE/RMSE by gap length
- [x] Real public dataset with downloader + checksum
- [x] Day 2: Kalman filter + RTS smoother (local level, local linear trend,
      level + 24 h seasonal), noise variances by maximum likelihood
- [x] Day 3: small learned imputer: masked-window MLP in NumPy with
      hand-written backprop, trained self-supervised on 2010-2012 and scored
      on held-out 2013-2014
- [x] Day 4: interactive browser demo at [ts-impute.vercel.app](https://ts-impute.vercel.app) — erase any gap on held-out 2013–2014 TEMP or PM2.5 windows and watch all five imputers run live in plain TypeScript

## Quick start

```bash
git clone https://github.com/MechStudents2029/ts-impute && cd ts-impute
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest -q
python -m ts_impute.benchmark          # downloads the data (~2 MB), writes results/
python -m ts_impute.heldout            # trains the learned imputer, held-out table
```

```python
import numpy as np
from ts_impute import linear_interpolation, spline_interpolation

x = np.array([1.0, np.nan, np.nan, 4.0, 5.0])
linear_interpolation(x)   # array([1., 2., 3., 4., 5.])

from ts_impute import kalman_seasonal, kalman_smooth
kalman_seasonal(hourly)  # any hourly 1-D array with NaNs: level + 24 h cycle
mean, std = kalman_smooth(x, "local_level")  # smoothed fill and its std

from ts_impute import LearnedImputer
imp = LearnedImputer(seed=0).fit(train_hourly)   # ~75 s on a CPU for 3 years
imp(test_hourly)                                 # or LearnedImputer.load(path)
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

### State-space smoothing (Day 2)

All three models are linear-Gaussian state-space models with a scalar
observation, written from scratch in `ts_impute/kalman.py`:

$$y_t = Z a_t + \varepsilon_t,\quad \varepsilon_t \sim \mathcal N(0, H), \qquad
a_{t+1} = T a_t + \eta_t,\quad \eta_t \sim \mathcal N(0, Q),$$

with $a_0 \sim \mathcal N(a_0, P_0)$.

| model | state $a_t$ | $T$ | $Z$ | fitted variances |
|---|---|---|---|---|
| local level | level $\mu_t$ | $1$ | $1$ | $q_\mu, H$ |
| local linear trend | $(\mu_t, \nu_t)$ level, slope | $\begin{pmatrix}1&1\\0&1\end{pmatrix}$ | $(1, 0)$ | $q_\mu, q_\nu, H$ |
| level + 24 h seasonal | $\mu_t$ and 3 cycles $(\gamma_j, \gamma_j^*)$ | $1 \oplus R(\lambda_1) \oplus R(\lambda_2) \oplus R(\lambda_3)$ | $(1, 1, 0, 1, 0, 1, 0)$ | $q_\mu, q_\gamma, H$ |

where $R(\lambda) = \begin{pmatrix}\cos\lambda & \sin\lambda\\ -\sin\lambda & \cos\lambda\end{pmatrix}$
and $\lambda_j = 2\pi j / 24$: a trigonometric seasonal with three harmonics
of the daily cycle, each allowed to drift with variance $q_\gamma$.

**Kalman filter.** Write $a_{t|t-1}, P_{t|t-1}$ for the mean and covariance
of $a_t$ given $y_0..y_{t-1}$, and $a_{t|t}, P_{t|t}$ after also seeing $y_t$.

*Predict.* Push the filtered Gaussian through the linear transition:

$$a_{t+1|t} = T a_{t|t}, \qquad P_{t+1|t} = T P_{t|t} T^\top + Q.$$

*Update.* $(a_t, y_t)$ given the past is jointly Gaussian with
$\operatorname{Cov}(a_t, y_t) = P_{t|t-1} Z^\top$ and
$\operatorname{Var}(y_t) = F_t = Z P_{t|t-1} Z^\top + H$. Conditioning a
Gaussian on one coordinate gives

$$v_t = y_t - Z a_{t|t-1}, \quad K_t = P_{t|t-1} Z^\top / F_t,$$
$$a_{t|t} = a_{t|t-1} + K_t v_t, \qquad P_{t|t} = P_{t|t-1} - K_t F_t K_t^\top.$$

**Missing observation = skip the update.** If $y_t$ is missing, the
information set at time $t$ is the same as at $t-1$, so
$a_{t|t} = a_{t|t-1}$ and $P_{t|t} = P_{t|t-1}$. Nothing is imputed inside
the filter and no fake value is fed back. Over a gap of length $L$ the
predict step alone runs $L$ times; for the local level the variance grows
linearly, $P_{t+k|t} = P_{t|t} + k q_\mu$ (tested exactly).
Equivalently, a missing $y_t$ is an observation with $H = \infty$: then
$K_t = 0$.

**Rauch-Tung-Striebel smoother.** The filter only uses the past, so inside a
gap it just extrapolates. The smoother adds the future. Since
$a_{t+1} = T a_t + \eta_t$, the pair $(a_t, a_{t+1})$ given $y_{0..t}$ is
Gaussian with cross-covariance $P_{t|t} T^\top$, and $a_t$ is conditionally
independent of $y_{t+1..n-1}$ given $a_{t+1}$. Conditioning on $a_{t+1}$ and
then averaging over $p(a_{t+1} \mid \text{all } y)$ gives, backwards from
$t = n-2$,

$$J_t = P_{t|t} T^\top P_{t+1|t}^{-1},$$
$$a_{t|n} = a_{t|t} + J_t\,(a_{t+1|n} - a_{t+1|t}), \qquad
P_{t|n} = P_{t|t} + J_t\,(P_{t+1|n} - P_{t+1|t})\,J_t^\top,$$

starting from $a_{n-1|n} = a_{n-1|n-1}$. Missing steps need no special case
here: their filtered moments already equal the predicted ones. The fill is
$\hat x_t = Z a_{t|n}$ and $\sqrt{Z P_{t|n} Z^\top}$ is its standard
deviation, which is largest in the middle of a gap (`kalman_smooth` returns
both). $J_t$ is computed with `np.linalg.solve`, never an explicit inverse.

**Likelihood.** By the prediction-error decomposition,
$p(y_{\text{obs}}) = \prod_{t \in O} p(y_t \mid y_{s<t,\, s \in O})$ and each
factor is $\mathcal N(v_t; 0, F_t)$, so

$$\log L(\theta) = -\tfrac12 \sum_{t \in O} \Big(\log 2\pi + \log F_t + \frac{v_t^2}{F_t}\Big).$$

The sum runs over observed steps only, so values hidden by the benchmark
never enter the fit (a test changes the hidden values by +1000 and checks the
output is bit-identical). The variances
$\theta = \log(q_\mu, [q_\nu \text{ or } q_\gamma], H)$ are fitted by
maximising $\log L$ with a from-scratch Nelder-Mead simplex on the
standardised series. The initial state uses a large prior variance
($P_0 = 10^4 I$ on the standardised scale, an approximate diffuse prior) and
the first $m$ observed terms are left out of the sum. For speed the fit uses
the last 8,760 hours (one year) of the masked series; the smoother then runs
over the whole series.

**Log scale for PM2.5 (`kalman_local_level_log`).** PM2.5 is
non-negative and right-skewed. This variant fits the local level to
$\log(1 + x)$ and returns $\exp(\hat m) - 1$, the posterior *median* on the
original scale rather than the mean. It is only run on series with no
negative values (so not on temperature).

### Learned imputer (Day 3)

`ts_impute/learned.py` is a masked-window MLP written from scratch in NumPy,
with the backward pass derived by hand. It is deliberately small (239,784
parameters, trains in about 75 s on one CPU) so that every line of it can be
read and checked.

**Input.** Take a window of $W = 168$ hours (one week) of the series with
NaNs. Let $m_t \in \{0, 1\}$ mark observed points and standardise by the
window's own observed mean $\mu$ and standard deviation $\sigma$, so one
network handles a clean week and a smog week alike:

$$z_t = m_t\,\frac{x_t - \mu}{\sigma}, \qquad
\ell_t = \frac{\operatorname{lin}_t - \mu}{\sigma},$$

where $\operatorname{lin}$ is linear interpolation inside the window. The
input vector is $u = [z, m, \ell, \phi(h_0)] \in \mathbb R^{3W+6}$, with
$\phi(h_0) = (\sin, \cos)(2\pi k h_0 / 24)$, $k = 1, 2, 3$, the hour of day
of the window's first point.

**Network.** Two tanh layers of width 256 and a linear output with one unit
per position in the window:

$$h_1 = \tanh(u W_1 + b_1), \quad h_2 = \tanh(h_1 W_2 + b_2), \quad
r = h_2 W_3 + b_3 \in \mathbb R^{W}.$$

**Output: a scaled correction to linear interpolation.**

$$\hat x_t = \operatorname{lin}_t + \sigma\, s_t\, r_t, \qquad
s_t = \sqrt{\frac{d_1 d_2}{d_1 + d_2}},$$

where $d_1$, $d_2$ are the distances from $t$ to the nearest observed point on
the left and on the right ($s_t = 0$ at observed points; with no observation
on one side, $s_t = \sqrt{d}$). Why this $s_t$: if the series were a random
walk with step variance $q$, then conditioned on the two gap endpoints the
point at distance $d_1, d_2$ deviates from the straight line with variance
$q\, d_1 d_2 / (d_1 + d_2)$ (a Brownian bridge). So $s_t$ is the shape of
linear interpolation's own error: zero at an observation, smallest next to
one, largest in the middle of a gap, growing like $\sqrt L$. The network only
has to learn an $O(1)$ correction $r_t$. With a zero output layer the imputer
is exactly linear interpolation inside any window that brackets the gap,
and on a long series close to it (windows that cut a gap at their edge see
one side only; `tests/test_learned_limits.py`).

**Self-supervised loss.** Training windows come from the training years.
In each window one contiguous gap of length $L$ (log-uniform on $1..96$ h) is
hidden on points that are really observed, and the loss is the weighted
squared error on those hidden points only, in standardised units:

$$\mathcal L = \frac{\sum_{b,t} g_{bt}\,\big(s_{bt} r_{bt} - y_{bt}\big)^2}{\sum_{b,t} g_{bt}},
\qquad y_{bt} = \frac{x_{bt} - \operatorname{lin}_{bt}}{\sigma_b},
\qquad g_{bt} = \frac{1}{L_b}\,[t \text{ hidden}].$$

The weight $1/L$ makes every window count equally; with plain per-point
averaging the 72 points of a long gap outvote a 1-hour gap 72 to 1 and the
model gets visibly worse on short gaps.

**Backward pass.** With $\delta_r = \partial \mathcal L / \partial r =
2\, g \odot s \odot (s \odot r - y) / \sum g$ and
$\tanh'(a) = 1 - \tanh^2(a)$:

$$\nabla W_3 = h_2^\top \delta_r, \quad
\delta_2 = (\delta_r W_3^\top) \odot (1 - h_2^2), \quad
\nabla W_2 = h_1^\top \delta_2, \quad
\delta_1 = (\delta_2 W_2^\top) \odot (1 - h_1^2), \quad
\nabla W_1 = u^\top \delta_1,$$

and each bias gradient is the column sum of the matching $\delta$. A test
compares every one of these entries with central finite differences
($\varepsilon = 10^{-6}$, max relative error $< 10^{-6}$).

**Training.** Adam ($\beta = 0.9, 0.999$), learning rate $10^{-3}$ with
cosine decay, weight decay $10^{-5}$ on the matrices, batch 128 windows,
8,000 steps, seed 0. Every 250 steps the loss on 2,048 fixed validation
windows drawn from 2012 is computed and the best checkpoint is kept.

**Inference.** Tile the series with windows at stride $W/8 = 21$ h. Each
missing point gets the average of the predictions of every window that
contains it, weighted by a Hann taper $\sin^2(\pi (k + \frac12)/W)$ of its
position $k$ in the window, so predictions made near a window edge (little
context on one side) count less. Windows with fewer than $W/4$ observed
points are skipped and anything left uncovered falls back to linear
interpolation. Observed values are copied through unchanged (tested).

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
of wall time on a single CPU for the five Day 1 baselines; with the four
Kalman imputers it took about 23 minutes (almost all of it in the
Nelder-Mead fits of the 2-state and 7-state models, each refitted on every
one of the 40 masked series).

## Results (measured 2026-12-16)

Best per column in bold. Day 1 baselines are unchanged (same masks, same
seeds); the four `kalman_*` rows are new. `kalman_local_level_log` is only
run on PM2.5.

### PM2.5 (µg/m³)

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

### Temperature (°C)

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

### What the numbers say

- **Linear interpolation was the Day 1 baseline to beat.** It won every
  PM2.5 column on MAE among the baselines and was best on temperature for
  gaps up to 6 h.
- **The cubic spline gets worse than doing nothing on long gaps.** For 72 h
  PM2.5 gaps its MAE (196.13) is 2.8x the global mean's (70.71); on 72 h
  temperature gaps (12.65 °C) it is also worse than the mean (10.55 °C). A
  smooth C² curve through noisy data near the gap edges swings far outside
  the data range when it has to bridge 72 unconstrained steps. It is only
  competitive at L=1 (best PM2.5 RMSE, 14.44 vs 14.67).
  The mechanism, with measured overshoot and negative-concentration counts,
  is worked out in [docs/spline-overshoot.md](docs/spline-overshoot.md).
  Which state-space model to pick, and why the trend model behaves like the
  spline, is in
  [docs/choosing-a-state-space-model.md](docs/choosing-a-state-space-model.md).
- **The fitted local level *is* linear interpolation here.** Maximum
  likelihood drives the observation noise to the floor on both series
  (seed 0, L=72 fit on standardised data: $H/q_\mu \approx 3 \times 10^{-8}$
  for PM2.5, $3 \times 10^{-7}$ for temperature). Hourly readings are smooth
  relative to their hour-to-hour changes, so the model treats each reading
  as exact. With $H \to 0$ the smoothed random-walk bridge between two
  exact endpoints is the straight line (tested), and the measured errors
  match linear interpolation to two decimals in every cell. The model adds
  something linear interpolation does not have: a standard deviation that
  grows like $\sqrt{k(L+1-k)/(L+1)}\,\sigma_\mu$ towards the middle of the
  gap.
- **The local linear trend does not help and can hurt.** On PM2.5 its slope
  variance goes to the floor ($10^{-10}$), so it collapses to the local level
  (72 h MAE 57.82 vs 57.78). On temperature the likelihood prefers a
  wandering slope ($q_\nu = 0.0027$), which is a cubic-spline-like
  extrapolator: 72 h MAE 9.06 °C, twice linear's 4.41. Good one-step
  likelihood does not mean good 72-step bridges.
- **The daily seasonal is the real Day 2 win, on temperature.** Level + 24 h
  seasonal cuts temperature MAE to 1.84 °C at 24 h (linear 4.26, seasonal
  naive 2.47) and 2.37 °C at 72 h (seasonal naive 3.08, linear 4.41): 23%
  better than the best Day 1 method at 72 h and best in every column from
  6 h up. It learns the average daily shape from all observed days instead
  of copying one possibly unusual day.
- **On PM2.5 the gains are small but consistent.** The seasonal model is best
  on MAE at 1, 24 and 72 h and on RMSE from 6 h up: 72 h MAE 56.67 vs
  linear's 57.78 (-1.9%), RMSE 82.85 vs 85.23 (-2.8%). PM2.5 has a weak
  daily cycle under multi-day episodes, which a seasonal with near-constant
  shape ($q_\gamma \approx 4 \times 10^{-6}$) picks up without the damage
  that copying yesterday does.
- **Log scale for PM2.5: mixed, reported as is.** `kalman_local_level_log`
  has the best 6 h MAE (16.63 vs linear's 17.17) but is worse than linear on
  RMSE at 1, 24 and 72 h (72 h: 87.34 vs 85.23), as expected from a median fill: interpolating in
  log space bends the bridge towards the lower endpoint, which helps the
  typical point and hurts on large spikes. Its fills are non-negative by
  construction (tested); the plain models' fills are not guaranteed to be,
  although with $H \to 0$ the local level never leaves the endpoint range.
- Long-gap errors for every method are still large in absolute terms (best
  PM2.5 72 h MAE 56.67 µg/m³). A univariate model only sees the gap's two
  ends and the average daily shape; the weather covariates are where the
  remaining signal is.

## Day 3: learned imputer on held-out years (measured 2026-12-17)

A learned model must not be scored on the data it was trained on, so this
comparison splits the series in time:

| years | hours | used for |
|---|---:|---|
| 2010-2011 | 17,520 | training windows |
| 2012 | 8,784 | validation: checkpoint selection only |
| 2013-2014 | 17,520 | test: the gap-masking protocol |

On the test years the protocol is exactly the one above (gap lengths
1/6/24/72 h, seeds 0-4, 40 gaps per seed, MAE/RMSE on hidden points only),
and linear interpolation, seasonal naive and the Day 2 seasonal Kalman are
re-run on the same masks. Every number below is therefore measured on the
same 2013-2014 hidden points. They are **not** the same numbers as the
full-series tables above (different years, and the test years have far fewer
natural gaps: 1.03% vs 4.72% for PM2.5); for example linear 72 h PM2.5 MAE is
56.71 here and 57.78 on the full series, the seasonal Kalman 55.50 vs 56.67.

Reproduce with `python -m ts_impute.heldout` (writes
[`results/heldout.md`](results/heldout.md),
[`results/heldout.csv`](results/heldout.csv), the training curves in
[`results/heldout_training.json`](results/heldout_training.json) and the
trained weights `results/learned_{pm25,TEMP}.npz`). Wall time 3 min 30 s
with 8 worker processes: about 75 s of training per series, the rest is
mostly the Kalman fits (one per masked series). Training is deterministic
for a given seed (tested); a second run reproduced the learned rows and
the saved weights byte for byte.

### PM2.5 (µg/m³), test years 2013-2014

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

### Temperature (°C), test years 2013-2014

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

Training: best validation checkpoint at step 4,250 of 8,000 for PM2.5 and
7,750 for temperature; 74 s and 77 s of training.

### What the Day 3 numbers say

- **Temperature, long gaps: the learned model wins.** 24 h MAE 1.85 °C vs
  2.07 for the seasonal Kalman (-11%) and 2.73 for seasonal naive; 72 h MAE
  2.29 vs 2.38 (-4%) and 3.16. RMSE is also best at 24 and 72 h (2.42 and
  2.95). It sees a whole week around the gap, so it can use the shape of the
  neighbouring days and the level on both sides at once.
- **PM2.5: it does not beat the Kalman on MAE.** At 72 h, 55.89 vs 55.50
  µg/m³ (+0.7%, a loss), although both beat linear (56.71); at 24 h, 38.38
  vs 38.18. On 72 h RMSE it is best, 80.48 vs 83.81 (-4.0%): fewer very
  large errors, slightly larger typical ones. At 24 h RMSE it ties the
  Kalman (63.31 vs 63.30).
- **Short gaps: it loses everywhere.** At 1 h and 6 h linear interpolation
  (or the Kalman) is better on both series and both metrics: PM2.5 1 h MAE
  8.19 vs 7.85 (+4%), 6 h 14.28 vs 13.25 (+8%); temperature 1 h 0.78 vs
  0.62 °C. For a one-hour hole the straight line between neighbours is
  almost the best possible guess and any learned correction mostly adds
  noise. A practical rule from these numbers: linear interpolation for
  gaps of a few hours, and the seasonal Kalman or the learned model for gaps
  of a day or more. (That switch is not implemented, because picking its
  threshold from this table would be tuning on the test years.)
- **The learned model is not a free win.** It needs a train/validation/test
  split, about 75 s of training per series and 240k parameters to land
  within a few percent of a 3-parameter state-space model whose variances
  are fitted in seconds. The Kalman also returns a standard deviation; this
  network returns a point estimate only.
- **Honesty note on tuning.** Two design choices (the Brownian-bridge output
  scale $s_t$ and the $1/L$ loss weight) were adopted after three short
  development runs that were scored on the 2013-2014 test years (without
  the Kalman baseline). Without them, short-gap errors were clearly worse
  (temperature 1 h MAE 1.44 °C in the first development run). So the test
  years are not perfectly untouched; a cleaner protocol would have made
  those choices on 2012 only. Window size, width, learning rate and step
  count were not tuned.
- The design choices, the derivation of the bridge scale and the failure
  cases (worse in the first hours of every gap, worse on winter PM2.5, a
  47% per-gap win rate against the Kalman on 72 h PM2.5 gaps) are written up
  with measured numbers in [docs/learned-imputer.md](docs/learned-imputer.md).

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
- Kalman models: Gaussian noise and time-invariant variances. PM2.5 is
  heavy-tailed and its volatility changes with pollution episodes, so the
  smoother's standard deviation is a model statement. Measured coverage of
  its bands on the masked gaps is in
  [docs/band-coverage.md](docs/band-coverage.md): close to nominal for the
  seasonal model on temperature, 92-95% at nominal 95% on PM2.5.
- The variances are fitted on the last year (8,760 h) of each masked series
  for speed, then applied to all five years. The approximate diffuse prior
  ($P_0 = 10^4 I$, first $m$ terms dropped) is not the exact diffuse
  likelihood.
- Nelder-Mead finds a local maximum; with 2-3 parameters and a fixed start
  this has been stable here, but it is not guaranteed.
- The seasonal model has one daily period with 3 harmonics; no weekly cycle.
- Learned imputer: one seed, one architecture, one training run per series;
  no error bars over training seeds. It is univariate like everything else
  here, sees at most one week of context, gives no uncertainty, and was
  trained on two years of one station. Natural outages longer than the
  one-week window are filled by one-sided windows (learned extrapolation
  from the nearest edge), which the benchmark does not score; only points
  with no usable window (fewer than $W/4$ observed) fall back to linear
  interpolation.

## Browser demo

**[ts-impute.vercel.app](https://ts-impute.vercel.app)** runs completely client-side
with zero backend and zero API keys (`web/`). Pick either `TEMP` or `PM2.5` and one of
six clean 10-day (240 h) windows from the held-out 2013–2014 test split, then click and
drag on the chart (or use the sliders / 1 h, 6 h, 24 h, 48 h, 72 h presets) to erase
any contiguous gap.

All five imputers execute live in plain TypeScript:

- `forwardFill`, `linearInterpolation`, and `cubicSpline` (Thomas algorithm)
- `seasonalKalman`: 7-state seasonal-level Kalman filter + RTS smoother with a toggleable
  95% confidence band, using variances fitted strictly on 2010–2012
- `learnedMlp`: forward pass of the trained 239,784-parameter masked-window MLP
  exported losslessly from `results/learned_TEMP.npz` and `results/learned_pm25.npz`

Vitest checks every TypeScript imputer against Python golden fixtures in CI
(worst-case absolute difference across 1 h, 6 h, 24 h and 72 h gaps: `0` for forward
fill, `1.4e-14` for linear, `4.5e-13` for cubic spline, `7.7e-11` for Kalman mean,
`3.2e-12` for Kalman std, and `2.8e-14` for the learned MLP). See
[docs/browser-demo.md](docs/browser-demo.md) for export pipeline and bundle details.

## Roadmap

- **Day 2 (done, v0.2.0):** Kalman filter + Rauch-Tung-Striebel smoother
  for local level, local linear trend and level + 24 h seasonal, written from
  scratch, noise variances fitted by maximum likelihood.
- **Day 3 (done, v0.3.0):** a masked-window MLP imputer in NumPy with
  hand-written backprop, trained self-supervised on 2010-2012 with the same
  kind of gap masking, scored on held-out 2013-2014.
- **Day 4 (done, v0.4.0):** interactive browser demo at
  [ts-impute.vercel.app](https://ts-impute.vercel.app) with pure TypeScript
  implementations of all five imputers (including the exported 239,784-parameter
  MLP weights and 7-state seasonal Kalman/RTS smoother) verified against Python
  in CI.

## Layout

```
src/ts_impute/
  methods.py    mean, forward fill, seasonal naive, linear, spline imputers
  spline.py     Thomas algorithm + natural cubic spline
  kalman.py     state-space models, Kalman filter, RTS smoother, ML fit
  learned.py    masked-window MLP imputer, manual backprop, Adam
  heldout.py    train/validation/test split by year + held-out benchmark
  masking.py    contiguous gap masking on observed stretches
  metrics.py    MAE / RMSE on hidden points
  data.py       UCI Beijing PM2.5 downloader + loader
  benchmark.py  protocol + CLI, writes results/
scripts/        spline overshoot, Kalman band-coverage, learned error analysis
docs/           write-ups of measured experiments
web/            Vite + TypeScript interactive browser demo + Vitest parity suite
tests/          pytest suite (CI on Python 3.10 and 3.12)
```

## License

MIT. Dataset: CC BY 4.0, cite Liang et al. (2015) above.
