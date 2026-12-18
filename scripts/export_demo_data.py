"""Export held-out 2013-2014 windows, trained MLP weights, Kalman parameters,
and Python parity fixtures for the browser demo in web/src/data/.

Run from the repo root:
    python scripts/export_demo_data.py
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import numpy as np

from ts_impute.data import CSV_NAME, load
from ts_impute.heldout import TRAIN_END
from ts_impute.kalman import fit, kalman_filter, rts_smoother, seasonal_level
from ts_impute.learned import LearnedImputer
from ts_impute.methods import forward_fill, linear_interpolation, spline_interpolation
from ts_impute.metrics import mae, rmse

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / CSV_NAME
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "web" / "src" / "data"

WINDOW_LEN = 240  # 10 days (168h MLP window tiles cleanly with 72h margin)

WINDOW_SPECS = [
    {
        "id": "temp-summer",
        "series": "TEMP",
        "title": "Summer diurnal swing",
        "subtitle": "Jul 10–19, 2014 · 20°C to 38°C",
        "unit": "°C",
        "start_idx": 39624,
        "default_gap_start": 96,
        "default_gap_len": 24,
    },
    {
        "id": "temp-winter",
        "series": "TEMP",
        "title": "Winter cold snap",
        "subtitle": "Jan 1–10, 2013 · -17°C to 1°C",
        "unit": "°C",
        "start_idx": 26304,
        "default_gap_start": 96,
        "default_gap_len": 24,
    },
    {
        "id": "temp-spring",
        "series": "TEMP",
        "title": "Spring warming trend",
        "subtitle": "Apr 20–29, 2013 · 1°C to 29°C",
        "unit": "°C",
        "start_idx": 28920,
        "default_gap_start": 84,
        "default_gap_len": 48,
    },
    {
        "id": "pm25-smog",
        "series": "pm2.5",
        "title": "Winter smog episode",
        "subtitle": "Feb 6–15, 2014 · peak 649 µg/m³",
        "unit": "µg/m³",
        "start_idx": 35928,
        "default_gap_start": 108,
        "default_gap_len": 24,
    },
    {
        "id": "pm25-multipeak",
        "series": "pm2.5",
        "title": "Autumn multi-peak cycle",
        "subtitle": "Nov 5–14, 2013 · 3 to 304 µg/m³",
        "unit": "µg/m³",
        "start_idx": 33696,
        "default_gap_start": 96,
        "default_gap_len": 24,
    },
    {
        "id": "pm25-clean",
        "series": "pm2.5",
        "title": "Moderate / clean-air week",
        "subtitle": "Apr 25–May 4, 2013 · 5 to 139 µg/m³",
        "unit": "µg/m³",
        "start_idx": 29040,
        "default_gap_start": 84,
        "default_gap_len": 24,
    },
]

PARITY_CASES = [
    ("temp-summer", 96, 24),
    ("temp-winter", 100, 6),
    ("pm25-smog", 108, 24),
    ("pm25-clean", 72, 72),
    ("temp-spring", 120, 1),
]


def _kalman_smooth_fixed(x: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Run seasonal_level Kalman filter + RTS smoother with pre-fitted variances."""
    x = np.asarray(x, dtype=float)
    obs = ~np.isnan(x)
    mu = float(x[obs].mean())
    sd = float(x[obs].std())
    sd = sd if sd > 0 else 1.0
    z = (x - mu) / sd
    model = seasonal_level(
        params["q_level"],
        params["q_season"],
        params["h"],
        period=params["period"],
        harmonics=params["harmonics"],
    )
    fr = kalman_filter(z, model, P0=np.eye(model.m) * params["p0_scale"])
    a_s, P_s = rts_smoother(fr, model)
    mean_z = a_s @ model.Z
    var_z = np.einsum("i,tij,j->t", model.Z, P_s, model.Z)
    mean = mean_z * sd + mu
    std = np.sqrt(np.maximum(var_z, 0.0)) * sd
    out_mean = x.copy()
    out_mean[~obs] = mean[~obs]
    out_std = np.where(obs, 0.0, std)
    return out_mean, out_std


def _encode_f32_b64(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return base64.b64encode(raw).decode("ascii")


def export_weights(series: str, npz_path: Path, out_path: Path) -> LearnedImputer:
    imp = LearnedImputer.load(npz_path)
    z = np.load(npz_path)
    keys = ("W1", "b1", "W2", "b2", "W3", "b3")
    payload = {
        "series": series,
        "window": int(z["window"]),
        "hidden": int(z["hidden"]),
        "n_params": imp.net.n_params,
        "dtype": "float32",
        "endian": "little",
        "shapes": {k: list(z[k].shape) for k in keys},
        "tensors_b64": {k: _encode_f32_b64(z[k]) for k in keys},
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return imp


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing dataset at {DATA_CSV}. Run download first.")

    rows = []
    with open(DATA_CSV, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)

    series_data = load(DATA_CSV)

    # 1. Fit seasonal_level Kalman parameters strictly on 2010-2012 (last 8,760 h = 2012)
    #    so there is zero leakage into the 2013-2014 demo windows.
    kalman_params = {}
    for series in ("TEMP", "pm2.5"):
        train = series_data[series][:TRAIN_END]
        obs = ~np.isnan(train)
        mu, sd = float(train[obs].mean()), float(train[obs].std())
        z = (train - mu) / sd
        model, ll, _ = fit(z, "seasonal_level", fit_window=8760)
        kalman_params[series] = {
            "kind": "seasonal_level",
            "fit_years": "2010-2012 (last 8760 h)",
            "period": 24,
            "harmonics": 3,
            "p0_scale": 1e4,
            "q_level": float(model.Q[0, 0]),
            "q_season": float(model.Q[1, 1]),
            "h": float(model.H),
            "loglik": float(ll),
        }

    # 2. Extract the 6 clean held-out 2013-2014 windows
    windows = []
    window_map = {}
    for spec in WINDOW_SPECS:
        idx = spec["start_idx"]
        assert idx >= TRAIN_END, f"Window {spec['id']} must be in held-out 2013-2014"
        seg = series_data[spec["series"]][idx : idx + WINDOW_LEN]
        assert not np.isnan(seg).any(), f"Window {spec['id']} has native NaNs"
        r = rows[idx]
        start_iso = (
            f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}"
            f"T{int(r['hour']):02d}:00"
        )
        entry = {
            "id": spec["id"],
            "series": spec["series"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "unit": spec["unit"],
            "start_idx": idx,
            "start_iso": start_iso,
            "start_hour": int(r["hour"]),
            "values": [float(v) for v in seg],
            "default_gap_start": spec["default_gap_start"],
            "default_gap_len": spec["default_gap_len"],
        }
        windows.append(entry)
        window_map[spec["id"]] = entry

    # 3. Load held-out benchmark summary from results/heldout.csv
    heldout_summary = []
    with open(RESULTS_DIR / "heldout.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            heldout_summary.append(
                {
                    "series": r["series"],
                    "gap_len": int(r["gap_len"]),
                    "method": r["method"],
                    "n_points": int(r["n_points"]),
                    "mae": float(r["mae"]),
                    "rmse": float(r["rmse"]),
                }
            )

    demo_payload = {
        "dataset": "UCI Beijing PM2.5 (2013–2014 held-out test split)",
        "window_len": WINDOW_LEN,
        "kalman_params": kalman_params,
        "heldout_summary": heldout_summary,
        "windows": windows,
    }
    (OUT_DIR / "demo_windows.json").write_text(
        json.dumps(demo_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Export trained MLP weights
    imputers = {
        "TEMP": export_weights("TEMP", RESULTS_DIR / "learned_TEMP.npz", OUT_DIR / "weights_temp.json"),
        "pm2.5": export_weights("pm2.5", RESULTS_DIR / "learned_pm25.npz", OUT_DIR / "weights_pm25.json"),
    }

    # 5. Generate golden parity fixtures for Vitest
    fixtures = []
    for win_id, gap_start, gap_len in PARITY_CASES:
        w = window_map[win_id]
        truth = np.asarray(w["values"], dtype=float)
        masked = truth.copy()
        masked[gap_start : gap_start + gap_len] = np.nan
        gap_mask = np.isnan(masked)

        ff = forward_fill(masked)
        lin = linear_interpolation(masked)
        spl = spline_interpolation(masked)
        k_mean, k_std = _kalman_smooth_fixed(masked, kalman_params[w["series"]])
        mlp = imputers[w["series"]](masked, hour0=w["start_hour"])

        preds = {
            "forward_fill": ff,
            "linear": lin,
            "cubic_spline": spl,
            "seasonal_kalman": k_mean,
            "learned_mlp": mlp,
        }
        metrics = {
            name: {
                "mae": mae(truth, pred, gap_mask),
                "rmse": rmse(truth, pred, gap_mask),
            }
            for name, pred in preds.items()
        }
        fixtures.append(
            {
                "window_id": win_id,
                "series": w["series"],
                "gap_start": gap_start,
                "gap_len": gap_len,
                "outputs": {
                    name: [float(v) for v in pred[gap_mask]]
                    for name, pred in preds.items()
                },
                "seasonal_kalman_std": [float(v) for v in k_std[gap_mask]],
                "metrics": metrics,
            }
        )

    (OUT_DIR / "parity_fixtures.json").write_text(
        json.dumps({"cases": fixtures}, indent=2) + "\n", encoding="utf-8"
    )

    print("Exported demo assets to", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.json")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
