# The learned imputer: how it works and where it fails

`ts_impute.learned.LearnedImputer` is a masked-window MLP written from
scratch in NumPy. This note explains the design choices one at a time, with
the measured numbers behind each, and lists the failure cases seen on the
held-out years. All numbers come from `results/heldout.md` and
`results/error_analysis.md` (test years 2013-2014, 5 seeds x 40 gaps,
measured 2026-12-17).

## 1. The task as a self-supervised problem

There is no labelled "true value of a missing point". But almost every hour
*is* observed, so we can manufacture labels: hide a stretch we know, ask the
model to fill it, and compare. That is exactly the benchmark's gap-masking
protocol, reused as a training signal. The only rule is that the hidden
stretches used for training must come from different years than the ones
used for scoring:

| years | role |
|---|---|
| 2010-2011 | training windows (random gaps, fresh every batch) |
| 2012 | 2,048 fixed validation windows, used only to keep the best checkpoint |
| 2013-2014 | the benchmark |

`tests/test_learned.py` checks that changing every value of the validation
or test segment leaves the trained weights bit-identical.

## 2. Why a window MLP and not an RNN

A bidirectional GRU is the textbook choice. A fixed window with a dense
network was picked instead because:

- the longest benchmark gap is 72 h, so a one-week window (168 h) always
  contains the gap plus at least 48 h of context on each side when the gap
  is centred;
- a dense layer can learn "copy the same hour from the neighbouring days"
  directly (a fixed linear map from position $t - 24k$ to $t$), which is the
  main structure in temperature;
- the backward pass is three matrix products and two tanh derivatives, so
  it is easy to derive by hand and to verify with finite differences. An
  RNN needs backprop through time over 168 steps.

The cost is a hard limit on context (one week) and no weight sharing across
positions, hence 239,784 parameters.

## 3. Per-window standardisation

PM2.5 ranges from single digits to over 900 µg/m³. Each window is shifted
and scaled by its own observed mean $\mu$ and standard deviation $\sigma$
before it enters the network, and the output is scaled back by $\sigma$.
The network therefore sees a smog week and a clean week as the same kind of
object, and a test checks that the inputs are exactly invariant to
$x \mapsto a + bx$. The price: the model cannot know the absolute level,
which matters for PM2.5 (high-pollution episodes behave differently).

## 4. Predict a correction, scaled like the interpolation error

The network does not predict the missing value. It predicts $r_t$ in

$$\hat x_t = \operatorname{lin}_t + \sigma\, s_t\, r_t,
\qquad s_t = \sqrt{\frac{d_1 d_2}{d_1 + d_2}}.$$

**Derivation of $s_t$.** Let $x$ be a random walk with step variance $q$,
observed at $a$ and $b = a + L + 1$. For a point $t = a + d_1 = b - d_2$,
$(x_t - x_a, x_b - x_a)$ is jointly Gaussian with variances $q d_1$ and
$q (d_1 + d_2)$ and covariance $q d_1$. Conditioning,

$$E[x_t \mid x_a, x_b] = x_a + \frac{d_1}{d_1 + d_2}(x_b - x_a) = \operatorname{lin}_t,
\qquad \operatorname{Var}[x_t \mid x_a, x_b] = q d_1 - \frac{(q d_1)^2}{q (d_1 + d_2)}
= q\,\frac{d_1 d_2}{d_1 + d_2}.$$

So under the simplest model of the series, linear interpolation is the
optimal fill and $s_t$ is the shape of its error. Writing the output as
$\operatorname{lin}_t + \sigma s_t r_t$ means:

- at an observed point $s_t = 0$, so observed values cannot move;
- one hour from an edge, $s_t \le 1$, so the network cannot make large
  corrections where the straight line is already good;
- a network with a zero output layer reproduces linear interpolation
  exactly for every gap that a window brackets, so training starts from the
  Day 1 baseline instead of from noise. On a long series a few windows cut
  a gap at their edge and see only one side of it (their local baseline is
  flat there); the Hann taper below gives those positions little weight.
  Measured on the benchmark masks, a zero-output network matches linear
  interpolation's MAE to within 0.01 in every cell.

**Measured effect.** In the first development run (no $s_t$, no gap
weighting, 2,000 steps) the temperature 1 h MAE on the test years was
1.44 °C against linear's 0.62. With $s_t$ it dropped to 1.00 (0.99 after
8,000 steps), and adding the $1/L$ weighting below brought it to 0.76. The
final run, with the validation split corrected to exactly the year 2012,
measured 0.78. These development runs were scored on the test years, which
is disclosed in the README.

## 5. Weighting each gap by $1/L$

The loss is a weighted mean of squared errors over hidden points. With
equal weight per *point*, a 72 h gap contributes 72 terms and a 1 h gap
one, so the optimiser all but ignores short gaps. Weighting each hidden
point by $1/L$ makes every training window count once. Gap lengths are drawn
log-uniformly on 1..96 h, so short and long gaps are both common.

## 6. Backward pass

With $a_1 = uW_1 + b_1$, $h_1 = \tanh a_1$, $a_2 = h_1 W_2 + b_2$,
$h_2 = \tanh a_2$, $r = h_2 W_3 + b_3$ and the loss
$\mathcal L = \sum g (s r - y)^2 / \sum g$:

$$\frac{\partial \mathcal L}{\partial r} = \frac{2\, g \odot s \odot (s \odot r - y)}{\sum g},$$

and the chain rule through the two layers, using $\tanh' = 1 - \tanh^2$,

$$\nabla W_3 = h_2^\top \delta_r,\;
\delta_2 = (\delta_r W_3^\top) \odot (1 - h_2^2),\;
\nabla W_2 = h_1^\top \delta_2,\;
\delta_1 = (\delta_2 W_2^\top) \odot (1 - h_1^2),\;
\nabla W_1 = u^\top \delta_1,$$

with bias gradients equal to the column sums of $\delta_r, \delta_2,
\delta_1$. The test perturbs every single parameter of a small network by
$\pm 10^{-6}$ and requires the central difference to agree with this to a
relative error below $10^{-6}$.

## 7. Inference by overlapping windows

At test time the gaps are wherever they are, so the series is covered with
windows every 21 h. Each missing point gets the average of all window
predictions that contain it, weighted by a Hann taper
$\sin^2(\pi (k + \frac12) / W)$ of its position $k$ in the window: a window
in which the point sits near the edge has seen little context on one side
and counts less.

## 8. Where it fails (measured)

**Short gaps and the first hours of long gaps.** On 1 h and 6 h gaps it is
worse than linear interpolation on both series (PM2.5 1 h MAE 8.19 vs
7.85, temperature 0.78 vs 0.62 °C). The same pattern shows inside long gaps:
for 72 h gaps, at 1-3 h from the nearest observation the learned model has
MAE 20.03 vs 19.04 for linear (PM2.5) and 1.36 vs 1.18 °C for the seasonal
Kalman (temperature). It only pulls ahead further in, e.g. temperature at
25-36 h from the edge: 2.49 vs Kalman 2.57 and linear 4.75 °C. The bridge
scale limits how much damage it can do near the edges, but does not
eliminate it.

**PM2.5 in winter.** On 72 h PM2.5 gaps that start in December-February
the learned model has MAE 88.12 µg/m³ vs 84.02 for the seasonal Kalman and
86.65 for linear; it is better in autumn (SON: 60.78 vs 65.41 and 66.81).
Winter is when heating-season smog episodes build and clear within a gap;
a univariate model of any kind cannot see them coming, and the window
standardisation hides the absolute level that would tell it an episode is
under way.

**Head-to-head it is close to a coin flip on PM2.5.** Over the 200 test
gaps of 72 h, the learned model has the lower per-gap MAE than the seasonal
Kalman in 47% of gaps (PM2.5) and 54% (temperature). Against linear it wins
53% (PM2.5) and 95% (temperature) of gaps. Its overall PM2.5 advantage is a
lower RMSE (80.48 vs 83.81 at 72 h), i.e. fewer very large misses, not a
better typical gap.

**No uncertainty.** The Kalman smoother returns a standard deviation whose
coverage was measured on Day 2. This model returns a point estimate only.

**Long natural outages.** The benchmark gaps are at most 72 h, so some
windows always see both ends of a gap. A natural outage longer than the
window cannot be bracketed: its points are filled only by windows that see
one side of it, i.e. by a learned extrapolation from the nearest edge, which
was rarely trained for long gaps (gap lengths stop at 96 h). Windows with
fewer than 42 observed hours out of 168 are skipped, and only points that no
usable window covers fall back to linear interpolation. This case is not
scored by the benchmark.

## Reproduce

```bash
python -m ts_impute.heldout                    # trains, writes results/heldout.* and the weights
python scripts/learned_error_analysis.py       # writes results/error_analysis.md (about 40 s)
```
