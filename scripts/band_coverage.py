"""Are the Kalman smoother's uncertainty bands calibrated on real gaps?

For each series, gap length and seed, mask gaps exactly as the benchmark
does, fit the model on the masked series, and check how often the hidden
truth falls inside the smoothed mean +/- z * sd, where sd^2 is the smoothed
state variance plus the observation noise H (the predictive variance of a
new reading). A calibrated 95% band covers ~95% of hidden points.

    python scripts/band_coverage.py --data-dir data
"""

from __future__ import annotations

import argparse

import numpy as np

from ts_impute.data import load_beijing_pm25
from ts_impute.kalman import kalman_smooth
from ts_impute.masking import mask_gaps

Z = {0.5: 0.6745, 0.8: 1.2816, 0.95: 1.9600}


def coverage(x, kind, gap_len, seeds, n_gaps=40, log=False):
    hits = {p: 0 for p in Z}
    width95, n = [], 0
    for seed in seeds:
        masked, gap, _ = mask_gaps(x, gap_len, n_gaps, np.random.default_rng(seed))
        mean, std, model = kalman_smooth(masked, kind, log=log, return_model=True)
        y = np.log1p(masked) if log else masked
        scale = np.nanstd(y)
        sd = np.sqrt(std[gap] ** 2 + model.H * scale**2)
        truth = x[gap]
        if log:  # the band is symmetric on the log1p scale
            centre, t = np.log1p(mean[gap]), np.log1p(truth)
            width95.append(np.expm1(centre + Z[0.95] * sd) - np.expm1(centre - Z[0.95] * sd))
        else:
            centre, t = mean[gap], truth
            width95.append(2 * Z[0.95] * sd)
        for p, z in Z.items():
            hits[p] += int(np.sum(np.abs(t - centre) <= z * sd))
        n += gap.sum()
    return {p: hits[p] / n for p in Z}, float(np.median(np.concatenate(width95))), n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args(argv)
    d = load_beijing_pm25(a.data_dir)
    runs = [("pm2.5", "local_level", False), ("pm2.5", "local_level", True),
            ("pm2.5", "seasonal_level", False),
            ("TEMP", "local_level", False), ("TEMP", "seasonal_level", False)]
    print("| series | model | L | n | 50% | 80% | 95% | median 95% width |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for series, kind, log in runs:
        for L in (6, 24, 72):
            cov, w, n = coverage(d[series], kind, L, range(a.seeds), log=log)
            name = kind + ("_log" if log else "")
            print(f"| {series} | {name} | {L} | {n} | {cov[0.5]:.1%} | "
                  f"{cov[0.8]:.1%} | {cov[0.95]:.1%} | {w:.2f} |", flush=True)


if __name__ == "__main__":
    main()
