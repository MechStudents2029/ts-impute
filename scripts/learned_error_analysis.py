"""Where does the learned imputer win or lose? Error analysis on the test years.

Re-creates the held-out masks (test years 2013-2014, seeds 0-4, 40 gaps per
seed) for 24 h and 72 h gaps, fills them with linear interpolation, the
seasonal Kalman and the trained learned model (results/learned_*.npz from
`python -m ts_impute.heldout`), and breaks the absolute error down by

  * distance from the hidden point to the nearest observed edge,
  * meteorological season of the gap (DJF, MAM, JJA, SON),
  * per-gap head-to-head: share of gaps where learned has the lower MAE.

    python scripts/learned_error_analysis.py --data-dir data --results results
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ts_impute.heldout import BASELINES, TRAIN_END, split
from ts_impute.learned import LearnedImputer
from ts_impute.masking import mask_gaps

METHODS = ("linear", "kalman_seasonal_24h", "learned_mlp")
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
EDGE_BINS = ((1, 3), (4, 12), (13, 24), (25, 36))


def month_of(test_index):
    """Calendar month of an hour index into the test years (from 2013-01-01)."""
    t = np.datetime64("2013-01-01T00") + np.asarray(test_index).astype("timedelta64[h]")
    return t.astype("datetime64[M]").astype(int) % 12 + 1


def _task(args):
    test, L, seed, model_path = args
    masked, gap, starts = mask_gaps(test, L, 40, np.random.default_rng(seed))
    fills = {
        "linear": BASELINES["linear"](masked),
        "kalman_seasonal_24h": BASELINES["kalman_seasonal_24h"](masked),
        "learned_mlp": LearnedImputer.load(model_path)(masked, hour0=0),
    }
    return L, starts, {k: np.abs(v - test) for k, v in fills.items()}


def analyse(test, results_list, L):
    rows = {"edge": {}, "season": {}, "h2h": {}}
    k = np.arange(L)
    edge = np.minimum(k + 1, L - k)  # distance to nearest observed point
    per_gap = {m: [] for m in METHODS}
    by_edge = {m: {b: [] for b in EDGE_BINS} for m in METHODS}
    by_season = {m: {} for m in METHODS}
    for LL, starts, err in results_list:
        if LL != L:
            continue
        for s in starts:
            season = SEASONS[int(month_of(s))]
            for m in METHODS:
                e = err[m][s:s + L]
                per_gap[m].append(e.mean())
                by_season[m].setdefault(season, []).append(e)
                for b in EDGE_BINS:
                    sel = (edge >= b[0]) & (edge <= b[1])
                    if sel.any():
                        by_edge[m][b].append(e[sel])
    for m in METHODS:
        rows["edge"][m] = {b: float(np.concatenate(v).mean())
                           for b, v in by_edge[m].items() if v}
        rows["season"][m] = {s: (float(np.concatenate(v).mean()), len(v))
                             for s, v in by_season[m].items()}
    pg = {m: np.array(v) for m, v in per_gap.items()}
    rows["h2h"] = {
        "vs_kalman": float(np.mean(pg["learned_mlp"] < pg["kalman_seasonal_24h"])),
        "vs_linear": float(np.mean(pg["learned_mlp"] < pg["linear"])),
        "n_gaps": int(pg["linear"].size),
    }
    return rows


def to_md(name, L, rows):
    out = [f"### `{name}`, {L} h gaps\n"]
    bins = [b for b in EDGE_BINS if b in rows["edge"]["linear"]]
    out.append("MAE by distance to the nearest observed point (hours)\n")
    out.append("| method | " + " | ".join(f"{a}-{b}" for a, b in bins) + " |")
    out.append("|---|" + "---:|" * len(bins))
    for m in METHODS:
        out.append(f"| {m} | " + " | ".join(f"{rows['edge'][m][b]:.2f}" for b in bins) + " |")
    seasons = [s for s in ("DJF", "MAM", "JJA", "SON") if s in rows["season"]["linear"]]
    out.append("\nMAE by season of the gap (number of gaps in brackets)\n")
    out.append("| method | " + " | ".join(
        f"{s} ({rows['season']['linear'][s][1]})" for s in seasons) + " |")
    out.append("|---|" + "---:|" * len(seasons))
    for m in METHODS:
        out.append(f"| {m} | " + " | ".join(
            f"{rows['season'][m][s][0]:.2f}" for s in seasons) + " |")
    h = rows["h2h"]
    out.append(f"\nPer-gap head-to-head over {h['n_gaps']} gaps: learned has the "
               f"lower gap MAE in {100 * h['vs_kalman']:.0f}% of gaps vs the "
               f"seasonal Kalman and {100 * h['vs_linear']:.0f}% vs linear.\n")
    return "\n".join(out)


def main(argv=None):
    from ts_impute.data import load_beijing_pm25

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = p.parse_args(argv)
    data = load_beijing_pm25(a.data_dir)
    res = Path(a.results)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    md = [f"Test years 2013-2014 (index {TRAIN_END} onwards), seeds 0-4 x 40 "
          "gaps, same masks as `python -m ts_impute.heldout`.\n"]
    for name in ("pm2.5", "TEMP"):
        _, test = split(data[name])
        model = res / f"learned_{name.replace('.', '')}.npz"
        tasks = [(test, L, s, model) for L in (24, 72) for s in range(5)]
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            out = list(ex.map(_task, tasks))
        for L in (24, 72):
            md.append(to_md(name, L, analyse(test, out, L)))
    text = "\n".join(md)
    (res / "error_analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
