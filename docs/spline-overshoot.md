# Why the natural cubic spline overshoots on long gaps

On the Day 1 benchmark the natural cubic spline is competitive on 1-hour
gaps but falls apart on long ones: on 72 h PM2.5 gaps its MAE is 196.13
µg/m³ versus 57.78 for a straight line and 70.71 for the global mean
(see the [README](../README.md#results-measured-2026-12-15)). This note
explains why, with numbers measured on 2026-12-15 by
[`scripts/spline_overshoot.py`](../scripts/spline_overshoot.py).

## The spline is a chord plus a curvature bump

Take one gap. Its bracketing observations are at $a$ and $b$, with
$h = b - a = L + 1$ for a gap of $L$ hidden steps. Inside $[a, b]$ there are
no knots, so the spline is a single cubic. Write $u = t - a$, $v = b - t$
and $M_a, M_b$ for the spline's second derivatives at the two ends. Subtract
the straight chord $\big(x_a v + x_b u\big)/h$ from the spline formula in
the README and everything collapses to

$$S(t) - \text{chord}(t) = -\frac{u\,v}{6h}\Big[M_a\,(h + v) + M_b\,(h + u)\Big].$$

At the midpoint $u = v = h/2$:

$$S\!\left(a + \tfrac h2\right) - \text{chord} = -\frac{h^2}{16}\,(M_a + M_b).$$

So the spline is linear interpolation plus a bump whose height grows with
the **square of the gap length** times the curvature at the gap edges.

## Where that curvature comes from

$M_a$ and $M_b$ are not chosen by the gap. They come out of the global
tridiagonal system, i.e. from the observed points around $a$ and $b$, where
the knots are 1 hour apart. Hourly PM2.5 is noisy, so the second derivative
there is set by hour-to-hour jitter. A curvature of a few µg/m³ per h²,
harmless across a 1-hour interval, is multiplied by $h^2/16 = 333$ when
$h = 73$.

The script checks the midpoint identity against the actual implementation:
the largest disagreement over all 200 gaps per row is between 6.5e-15 and
2.7e-12, i.e. floating-point round-off.

## Measured overshoot

Same protocol as the benchmark (5 seeds x 40 gaps per row). "Overshoot" is
how far the spline fill leaves the range spanned by the two bracketing
observations and the hidden truth (0 if it stays inside). Units are µg/m³
for PM2.5 and °C for temperature.

| series | L | share of gaps overshooting | median | p90 | max | negative fills | median abs(midpoint - chord) | max abs(formula - measured) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pm2.5 | 1 | 20.5% | 0.00 | 2.16 | 27.91 | 1 / 200 | 2.10 | 4.7e-14 |
| pm2.5 | 6 | 54.5% | 0.81 | 18.07 | 128.39 | 23 / 1200 | 12.81 | 8.5e-14 |
| pm2.5 | 24 | 73.5% | 15.95 | 132.36 | 1416.38 | 630 / 4800 | 43.37 | 4.5e-13 |
| pm2.5 | 72 | 76.5% | 67.78 | 445.82 | 4637.62 | 3919 / 14400 | 127.57 | 2.7e-12 |
| TEMP | 1 | 25.5% | 0.00 | 0.32 | 1.11 | n/a | 0.26 | 6.5e-15 |
| TEMP | 6 | 49.0% | 0.00 | 1.48 | 5.20 | n/a | 1.30 | 8.9e-15 |
| TEMP | 24 | 70.0% | 1.81 | 8.32 | 31.32 | n/a | 4.34 | 1.4e-14 |
| TEMP | 72 | 84.0% | 9.52 | 31.86 | 73.01 | n/a | 11.58 | 4.3e-14 |

Takeaways:

- The median midpoint bump grows from 2.10 to 127.57 µg/m³ as the gap goes
  from 1 to 72 hours, roughly tracking the $h^2$ factor damped by the fact
  that $M_a + M_b$ varies in sign.
- For 72 h PM2.5 gaps, 3,919 of 14,400 filled values (27%) are **negative
  concentrations**, which cannot happen: every observed PM2.5 value in the
  dataset is between 0 and 994 µg/m³. The worst single gap leaves the data
  range by 4,637.62 µg/m³.
- Temperature is smoother, so the bumps are smaller, but a 72 h gap still
  overshoots by a median 9.52 °C.

## What to do instead

- Use a spline only for short gaps (here, a few hours), and fall back to
  linear or a model-based method beyond that.
- Fit a *smoothing* spline or a local spline from a few points on each side
  instead of interpolating every noisy observation; the edge curvature, and
  so the bump, shrinks.
- Clip to physical bounds (PM2.5 >= 0). This hides the symptom, not the
  cause.
- Use a model whose uncertainty grows inside the gap instead of a curve
  that is forced to be smooth across it: that is the Day 2 Kalman smoother.

Reproduce: `python scripts/spline_overshoot.py --data-dir data`.
