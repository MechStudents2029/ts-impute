"""Held-out benchmark for the learned imputer.

A learned model must not be scored on the data it was trained on, so this
benchmark splits each series in time:

    2010-01-01 .. 2011-12-31   training windows
    2012-01-01 .. 2012-12-31   validation (checkpoint selection only)
    2013-01-01 .. 2014-12-31   test: the gap-masking protocol runs here

On the test years it applies exactly the Day 1-2 protocol (gap lengths
1/6/24/72 h, seeds 0..4, 40 gaps per seed, `mask_gaps` with one observed
point of context each side, MAE/RMSE on hidden points only) and re-runs the
baselines on the same masks, so every number in the output table is
measured on the same 2013-2014 hidden points. These numbers are therefore
not directly comparable with the full-series table in results/results.md.

    python -m ts_impute.heldout --data-dir data --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .benchmark import DEFAULT_GAPS, DEFAULT_SERIES, to_markdown
from .kalman import kalman_seasonal
from .learned import LearnedImputer
from .masking import mask_gaps
from .methods import linear_interpolation, seasonal_naive

VAL_START = 17520  # first hour of 2012-01-01 (2010, 2011 = 365 + 365 days)
TRAIN_END = 26304  # first hour of 2013-01-01 (2012 is a leap year: + 366 days)
BASELINES = {
    "linear": linear_interpolation,
    "seasonal_naive_24h": seasonal_naive,
    "kalman_seasonal_24h": kalman_seasonal,
}
LEARNED_NAME = "learned_mlp"


def split(x, train_end=TRAIN_END):
    """Return (train, test) pieces of a series; they share no time step."""
    x = np.asarray(x, dtype=float)
    return x[:train_end], x[train_end:]


def _one_task(args):
    test, L, seed, n_gaps, methods = args
    rng = np.random.default_rng(seed)
    masked, gap, _ = mask_gaps(test, L, n_gaps, rng)
    truth = test[gap]
    out = {}
    for name, fn in methods.items():
        if isinstance(fn, str):  # baselines travel by name (closures don't pickle)
            fn = BASELINES[fn]
        t0 = time.perf_counter()
        filled = fn(masked)
        out[name] = (np.abs(filled[gap] - truth), time.perf_counter() - t0)
    return L, seed, out


def evaluate(test, methods, gap_lengths=DEFAULT_GAPS, seeds=range(5),
             n_gaps=40, workers=1):
    """Gap-masking protocol on a test series. Same row format as
    `benchmark.run`. ``methods`` maps a name to an imputer, or to the name
    of an entry in `BASELINES`."""
    tasks = [(test, L, s, n_gaps, methods) for L in gap_lengths for s in seeds]
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
            results = list(ex.map(_one_task, tasks))
    else:
        results = [_one_task(t) for t in tasks]
    rows = []
    for L in gap_lengths:
        for name in methods:
            parts = [r[2][name] for r in results if r[0] == L]
            e = np.concatenate([p[0] for p in parts])
            rows.append({"gap_len": L, "method": name, "n_points": int(e.size),
                         "mae": float(e.mean()),
                         "rmse": float(np.sqrt(np.mean(e ** 2))),
                         "seconds": float(sum(p[1] for p in parts))})
    return rows


def main(argv=None):
    from .data import load_beijing_pm25

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--series", nargs="+", default=list(DEFAULT_SERIES))
    p.add_argument("--gaps", nargs="+", type=int, default=list(DEFAULT_GAPS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n-gaps", type=int, default=40)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--window", type=int, default=168)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-kalman", action="store_true",
                   help="skip the (slow) Kalman baseline")
    a = p.parse_args(argv)

    data = load_beijing_pm25(a.data_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.series
    all_rows, md, training = [], [], {}
    for name in tag:
        train, test = split(data[name])
        t0 = time.perf_counter()
        # fit() holds out the last val_frac of what it is given: exactly 2012
        imp = LearnedImputer(window=a.window, hidden=a.hidden, steps=a.steps,
                             val_frac=(TRAIN_END - VAL_START) / TRAIN_END,
                             seed=a.train_seed).fit(train)
        train_sec = time.perf_counter() - t0
        training[name] = {
            "train_hours": VAL_START, "val_hours": TRAIN_END - VAL_START,
            "test_hours": int(test.size),
            "params": imp.net.n_params, "steps": a.steps,
            "best_step": int(imp.best_step), "seconds": round(train_sec, 1),
            "history": imp.history,
        }
        print(f"{name}: trained {imp.net.n_params} params in {train_sec:.0f} s, "
              f"best step {imp.best_step}", flush=True)
        imp.save(out / f"learned_{name.replace('.', '')}.npz")
        methods = {k: k for k in BASELINES}
        if a.no_kalman:
            methods.pop("kalman_seasonal_24h")
        methods[LEARNED_NAME] = imp
        # workers inherit this before importing numpy (spawn): one BLAS thread each
        for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"
        rows = evaluate(test, methods, a.gaps, range(a.seeds), a.n_gaps,
                        workers=a.workers)
        for r in rows:
            r["series"] = name
        all_rows += rows
        missing = np.isnan(test).mean() * 100
        md.append(f"### `{name}` test years 2013-2014 ({test.size} hourly "
                  f"points, {missing:.2f}% naturally missing)\n")
        md.append(f"MAE\n\n{to_markdown(rows, 'mae')}\n")
        md.append(f"RMSE\n\n{to_markdown(rows, 'rmse')}\n")
    header = (f"Held-out test years 2013-2014. Learned model trained on "
              f"2010-2011, checkpoint chosen on 2012. Gap lengths {a.gaps} h, "
              f"{a.seeds} seeds x {a.n_gaps} gaps per (series, gap length). "
              f"Best per column in bold.\n")
    (out / "heldout.md").write_text(header + "\n" + "\n".join(md))
    fields = ["series", "gap_len", "method", "n_points", "mae", "rmse", "seconds"]
    with open(out / "heldout.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k])
                        for k in fields})
    (out / "heldout_training.json").write_text(json.dumps(training, indent=1))
    print(header)
    print("\n".join(md))


if __name__ == "__main__":
    main()
