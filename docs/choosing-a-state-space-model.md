# Choosing a state-space model for gap filling

Day 2 added three structural models. They differ only in the state vector,
yet on the same masked series they behave very differently once a gap gets
long. This note explains what each model assumes happens *inside* a gap,
what that implies for the fill, and what the benchmark measured
(5 seeds x 40 gaps per cell, `python -m ts_impute.benchmark`, 2026-12-16).

## What each model extrapolates

Inside a gap the smoother has two pieces of information: the state just
before the gap and the state just after it. The fill is the model's most
likely path between them, and the transition matrix $T$ decides what
"most likely" means.

| model | prior belief about the gap | mean fill inside a gap |
|---|---|---|
| local level | the level does a random walk | straight line between the two smoothed edge levels (a Brownian bridge) |
| local linear trend | the *slope* does a random walk | cubic curve matching level and slope at both edges (an integrated-random-walk bridge, i.e. a cubic smoothing spline) |
| level + 24 h seasonal | level does a random walk, plus a daily shape that rotates forward each hour | straight line in level **plus** the learned daily shape continued through the gap |

The second column is the whole story. A random-walk level has no memory
of direction, so the best guess is to interpolate. A random-walk slope
*does* remember direction, so it keeps going: near the edges the series'
last hourly slope is extrapolated into the gap and the curve has to bend
back to meet the far edge. That is the same mechanism as the natural
spline overshoot in [spline-overshoot.md](spline-overshoot.md), only
damped by the fitted noise.

## What maximum likelihood chose

Variances are fitted on the standardised series (seed 0, 72 h masks):

| series | model | $q_\mu$ | second variance | $H$ |
|---|---|---:|---:|---:|
| PM2.5 | local level | 0.060 | | 1.5e-9 |
| PM2.5 | local linear trend | 0.060 | $q_\nu$ = 1e-10 (floor) | 1e-10 (floor) |
| PM2.5 | level + seasonal | 0.058 | $q_\gamma$ = 3.6e-6 | 1.2e-9 |
| TEMP | local level | 0.016 | | 4.5e-9 |
| TEMP | local linear trend | 0.0067 | $q_\nu$ = 0.0027 | 7.7e-4 |
| TEMP | level + seasonal | 0.0085 | $q_\gamma$ = 4.2e-7 | 5.2e-4 |

Three things follow directly:

1. **$H \approx 0$ makes the local level identical to linear
   interpolation.** The observations are treated as exact, so the bridge
   runs straight between the raw edge values. Measured MAE matches
   `linear` to two decimals in all 8 cells.
2. **On PM2.5 the trend model switches its slope off** ($q_\nu$ at the
   floor), collapsing to the local level (72 h MAE 57.82 vs 57.78).
3. **On temperature the trend model keeps a wandering slope**, because
   hour-to-hour temperature really does move in runs (morning warm-up,
   evening cool-down). One step ahead that is a good model. Seventy-two
   steps ahead it is a bad one.

## Measured MAE

| series | model | L=1 | L=6 | L=24 | L=72 |
|---|---|---:|---:|---:|---:|
| PM2.5 | linear (Day 1) | 8.33 | 17.17 | 31.31 | 57.78 |
| PM2.5 | local level | 8.33 | 17.17 | 31.31 | 57.78 |
| PM2.5 | local linear trend | 8.33 | 17.17 | 31.31 | 57.82 |
| PM2.5 | level + seasonal | **8.32** | 16.95 | **30.74** | **56.67** |
| TEMP | linear (Day 1) | **0.57** | 1.21 | 4.26 | 4.41 |
| TEMP | seasonal naive (Day 1) | 2.17 | 2.58 | 2.47 | 3.08 |
| TEMP | local level | 0.57 | 1.21 | 4.26 | 4.41 |
| TEMP | local linear trend | 0.59 | 1.05 | 5.55 | 9.06 |
| TEMP | level + seasonal | 0.59 | **1.03** | **1.84** | **2.37** |

The trend model is the best of the non-seasonal models at L=6 on
temperature (1.05 vs 1.21), where continuing the current slope for a few
hours is right, and the worst at L=72 (9.06, twice linear's 4.41).

## A rule of thumb

- **Gaps shorter than the series' "memory" (a few steps):** any of them;
  the local level is linear interpolation plus an honest error bar.
- **The series has a clock-driven cycle (temperature, load, traffic):** add
  the seasonal component. It was best on temperature in every column from
  6 h up, 23% better than seasonal naive at 72 h, because it averages the
  daily shape over all observed days instead of copying one.
- **Avoid a stochastic slope for long gaps** unless the slope really
  persists for the length of the gap. One-step likelihood rewards it for
  short-term momentum and the benchmark punishes it for long bridges.
- **Check the fitted variances.** $H$ at the floor means "the data are
  smooth at this sampling rate"; a slope variance at the floor means "no
  trend"; a seasonal variance near zero means "the daily shape is stable".
  They tell you which simpler method the model has turned into.

Likelihood is not a safe model-selection criterion here. On the same
temperature fit (seed 0, 72 h masks, last 8,760 h) the maximised
log-likelihoods are 5,301.3 for the local level, 5,537.3 for the local
linear trend and 7,315.0 for level + seasonal. The seasonal model wins on
both likelihood and gap error, but between the two non-seasonal models AIC
prefers the trend model by 236 nats for one extra parameter, and that model
has twice the 72 h error. If gap filling is the goal, select models on
masked-gap error like this benchmark does, not on one-step in-sample fit.
