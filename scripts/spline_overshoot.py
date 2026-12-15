"""Measure how far the natural cubic spline overshoots inside masked gaps.

For each artificial gap [s, s+L) (same protocol and seeds as the benchmark)
we compare the spline fill to the range spanned by the two bracketing
observations and the hidden truth, and record:

* overshoot = how far the fill leaves [lo, hi] (0 if it stays inside),
* the share of gaps with any overshoot,
* for PM2.5, how many filled points are negative (physically impossible),
* the spline's deviation from the straight chord at the gap midpoint, next to
  the closed-form prediction -h^2 (M_a + M_b) / 16 (see docs/spline-overshoot.md).

    python scripts/spline_overshoot.py --data-dir data
"""

from __future__ import annotations

import argparse

import numpy as np

from ts_impute.data import load_beijing_pm25
from ts_impute.masking import mask_gaps
from ts_impute.spline import NaturalCubicSpline


def analyse(series, gap_len, seeds=range(5), n_gaps=40):
    over, mid_dev, mid_pred, neg = [], [], [], 0
    t = np.arange(series.size, dtype=float)
    for seed in seeds:
        masked, gap, starts = mask_gaps(series, gap_len, n_gaps,
                                        np.random.default_rng(seed))
        obs = ~np.isnan(masked)
        spline = NaturalCubicSpline(t[obs], masked[obs])
        filled = masked.copy()
        filled[~obs] = spline(t[~obs])
        knot_index = {int(k): i for i, k in enumerate(t[obs])}
        neg += int((filled[gap] < 0).sum())
        for s in starts:
            a, b = s - 1, s + gap_len
            seg, truth = filled[s:b], series[s:b]
            lo = min(series[a], series[b], truth.min())
            hi = max(series[a], series[b], truth.max())
            over.append(max(seg.max() - hi, lo - seg.min(), 0.0))
            h = b - a
            mid = a + h / 2  # continuous midpoint of the bracketing interval
            mid_dev.append(float(spline(mid)) - (series[a] + series[b]) / 2)
            Ma, Mb = spline.M[knot_index[a]], spline.M[knot_index[b]]
            mid_pred.append(-h**2 * (Ma + Mb) / 16)
    over = np.array(over)
    return {
        "gaps": over.size,
        "share_overshooting": float((over > 0).mean()),
        "median_overshoot": float(np.median(over)),
        "p90_overshoot": float(np.percentile(over, 90)),
        "max_overshoot": float(over.max()),
        "negative_points": neg,
        "hidden_points": int(over.size * gap_len),
        "mid_dev": np.array(mid_dev),
        "mid_pred": np.array(mid_pred),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    a = p.parse_args(argv)
    data = load_beijing_pm25(a.data_dir)
    print("| series | L | share of gaps overshooting | median | p90 | max |"
          " negative fills | median abs(midpoint - chord) |"
          " max abs(formula - measured) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("pm2.5", "TEMP"):
        for L in (1, 6, 24, 72):
            r = analyse(data[name], L)
            neg = (f"{r['negative_points']} / {r['hidden_points']}"
                   if name == "pm2.5" else "n/a")
            dev = np.median(np.abs(r["mid_dev"]))
            err = np.max(np.abs(r["mid_dev"] - r["mid_pred"]))
            print(f"| {name} | {L} | {r['share_overshooting']:.1%} | "
                  f"{r['median_overshoot']:.2f} | {r['p90_overshoot']:.2f} | "
                  f"{r['max_overshoot']:.2f} | {neg} | {dev:.2f} | {err:.1e} |")


if __name__ == "__main__":
    main()
