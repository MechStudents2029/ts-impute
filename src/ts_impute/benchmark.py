"""Gap-masking benchmark.

Protocol: for each series, gap length L and seed, hide `n_gaps` contiguous
gaps of length L inside stretches that are really observed (see
`mask_gaps`), run every imputer on the masked series (which still contains
its natural NaNs), and score MAE / RMSE only on the hidden points. Errors are
pooled over all hidden points of all seeds.

    python -m ts_impute.benchmark --data-dir data --out results
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .masking import mask_gaps
from .kalman import KALMAN_METHODS
from .methods import METHODS

DEFAULT_GAPS = (1, 6, 24, 72)
DEFAULT_SERIES = ("pm2.5", "TEMP")
ALL_METHODS = {**METHODS, **KALMAN_METHODS}


def methods_for(series, methods=ALL_METHODS):
    """Drop imputers marked `positive_only` (log-scale models) when the
    series has negative observed values."""
    x = np.asarray(series, dtype=float)
    nonpos = bool(np.nanmin(x) < 0)
    return {k: f for k, f in methods.items()
            if not (nonpos and getattr(f, "positive_only", False))}


def run(series, gap_lengths=DEFAULT_GAPS, seeds=range(5), n_gaps=40,
        methods=METHODS):
    """Benchmark imputers on one series. Returns a list of row dicts."""
    series = np.asarray(series, dtype=float)
    rows = []
    for L in gap_lengths:
        abs_err = {m: [] for m in methods}
        sec = {m: 0.0 for m in methods}
        for seed in seeds:
            rng = np.random.default_rng(seed)
            masked, gap, _ = mask_gaps(series, L, n_gaps, rng)
            truth = series[gap]
            for name, fn in methods.items():
                t0 = time.perf_counter()
                filled = fn(masked)
                sec[name] += time.perf_counter() - t0
                abs_err[name].append(np.abs(filled[gap] - truth))
        for name in methods:
            e = np.concatenate(abs_err[name])
            rows.append({
                "gap_len": L,
                "method": name,
                "n_points": int(e.size),
                "mae": float(e.mean()),
                "rmse": float(np.sqrt(np.mean(e**2))),
                "seconds": sec[name],
            })
    return rows


def to_markdown(rows, metric):
    gaps = sorted({r["gap_len"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lut = {(r["method"], r["gap_len"]): r[metric] for r in rows}
    head = "| method | " + " | ".join(f"L={g}" for g in gaps) + " |"
    sep = "|---|" + "---:|" * len(gaps)
    lines = [head, sep]
    for m in methods:
        best = [min(lut[(k, g)] for k in methods) for g in gaps]
        cells = []
        for g, b in zip(gaps, best):
            v = lut[(m, g)]
            cells.append(f"**{v:.2f}**" if v == b else f"{v:.2f}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    from .data import load_beijing_pm25

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--series", nargs="+", default=list(DEFAULT_SERIES))
    p.add_argument("--gaps", nargs="+", type=int, default=list(DEFAULT_GAPS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n-gaps", type=int, default=40)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS),
                   choices=list(ALL_METHODS))
    a = p.parse_args(argv)
    chosen = {k: ALL_METHODS[k] for k in a.methods}

    data = load_beijing_pm25(a.data_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, md = [], []
    for name in a.series:
        x = data[name]
        rows = run(x, a.gaps, range(a.seeds), a.n_gaps,
                   methods=methods_for(x, chosen))
        for r in rows:
            r["series"] = name
        all_rows += rows
        missing = np.isnan(x).mean() * 100
        md.append(f"### `{name}` ({x.size} hourly points, "
                  f"{missing:.2f}% naturally missing)\n")
        md.append(f"MAE\n\n{to_markdown(rows, 'mae')}\n")
        md.append(f"RMSE\n\n{to_markdown(rows, 'rmse')}\n")
    header = (f"Gap lengths {a.gaps} h, {a.seeds} seeds x {a.n_gaps} gaps "
              f"per (series, gap length). Best per column in bold.\n")
    (out / "results.md").write_text(header + "\n" + "\n".join(md))
    fields = ["series", "gap_len", "method", "n_points", "mae", "rmse", "seconds"]
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k])
                        for k in fields})
    print(header)
    print("\n".join(md))


if __name__ == "__main__":
    main()
