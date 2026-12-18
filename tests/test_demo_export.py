"""Verify exported browser-demo JSON assets stay in sync with Python models
and measured results (runs completely offline without raw data/)."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ts_impute.heldout import TRAIN_END
from ts_impute.kalman import kalman_filter, rts_smoother, seasonal_level
from ts_impute.learned import LearnedImputer
from ts_impute.methods import forward_fill, linear_interpolation, spline_interpolation
from ts_impute.metrics import mae, rmse

ROOT = Path(__file__).resolve().parents[1]
WEB_DATA = ROOT / "web" / "src" / "data"
RESULTS = ROOT / "results"


def _load_json(name: str) -> dict:
    return json.loads((WEB_DATA / name).read_text(encoding="utf-8"))


def test_demo_windows_are_clean_and_heldout():
    demo = _load_json("demo_windows.json")
    assert demo["window_len"] == 240
    assert len(demo["windows"]) == 6
    series_seen = {w["series"] for w in demo["windows"]}
    assert series_seen == {"TEMP", "pm2.5"}
    for w in demo["windows"]:
        assert w["start_idx"] >= TRAIN_END, f"{w['id']} leaks training split"
        vals = np.asarray(w["values"], dtype=float)
        assert vals.shape == (240,)
        assert np.isfinite(vals).all()
        assert 0 <= w["start_hour"] < 24


def test_demo_heldout_summary_matches_csv():
    demo = _load_json("demo_windows.json")
    with open(RESULTS / "heldout.csv", newline="") as fh:
        expected = [
            {
                "series": r["series"],
                "gap_len": int(r["gap_len"]),
                "method": r["method"],
                "n_points": int(r["n_points"]),
                "mae": float(r["mae"]),
                "rmse": float(r["rmse"]),
            }
            for r in csv.DictReader(fh)
        ]
    assert demo["heldout_summary"] == expected


@pytest.mark.parametrize(
    "json_name, npz_name",
    [
        ("weights_temp.json", "learned_TEMP.npz"),
        ("weights_pm25.json", "learned_pm25.npz"),
    ],
)
def test_exported_weights_match_npz_bit_for_bit(json_name: str, npz_name: str):
    payload = _load_json(json_name)
    z = np.load(RESULTS / npz_name)
    assert payload["window"] == int(z["window"])
    assert payload["hidden"] == int(z["hidden"])
    assert payload["dtype"] == "float32"
    total = 0
    for key in ("W1", "b1", "W2", "b2", "W3", "b3"):
        want = np.asarray(z[key], dtype="<f4")
        assert payload["shapes"][key] == list(want.shape)
        raw = base64.b64decode(payload["tensors_b64"][key])
        got = np.frombuffer(raw, dtype="<f4").reshape(want.shape)
        assert np.array_equal(got, want), f"mismatch in {json_name}:{key}"
        total += want.size
    assert payload["n_params"] == total


def test_parity_fixtures_match_python_imputers():
    demo = _load_json("demo_windows.json")
    fixtures = _load_json("parity_fixtures.json")["cases"]
    windows = {w["id"]: w for w in demo["windows"]}
    imputers = {
        "TEMP": LearnedImputer.load(RESULTS / "learned_TEMP.npz"),
        "pm2.5": LearnedImputer.load(RESULTS / "learned_pm25.npz"),
    }

    assert len(fixtures) >= 5
    for fx in fixtures:
        w = windows[fx["window_id"]]
        series = fx["series"]
        g0, glen = fx["gap_start"], fx["gap_len"]
        truth = np.asarray(w["values"], dtype=float)
        masked = truth.copy()
        masked[g0 : g0 + glen] = np.nan
        gap = np.isnan(masked)

        kp = demo["kalman_params"][series]
        obs = ~gap
        mu, sd = float(masked[obs].mean()), float(masked[obs].std())
        z = (masked - mu) / (sd if sd > 0 else 1.0)
        model = seasonal_level(
            kp["q_level"],
            kp["q_season"],
            kp["h"],
            period=kp["period"],
            harmonics=kp["harmonics"],
        )
        fr = kalman_filter(z, model, P0=np.eye(model.m) * kp["p0_scale"])
        a_s, P_s = rts_smoother(fr, model)
        k_mean = (a_s @ model.Z) * sd + mu
        k_std = np.sqrt(np.maximum(np.einsum("i,tij,j->t", model.Z, P_s, model.Z), 0.0)) * sd

        preds = {
            "forward_fill": forward_fill(masked),
            "linear": linear_interpolation(masked),
            "cubic_spline": spline_interpolation(masked),
            "seasonal_kalman": np.where(obs, masked, k_mean),
            "learned_mlp": imputers[series](masked, hour0=w["start_hour"]),
        }
        for name, pred in preds.items():
            np.testing.assert_allclose(pred[gap], fx["outputs"][name], atol=1e-12, rtol=0)
            assert abs(mae(truth, pred, gap) - fx["metrics"][name]["mae"]) < 1e-12
            assert abs(rmse(truth, pred, gap) - fx["metrics"][name]["rmse"]) < 1e-12
        np.testing.assert_allclose(k_std[gap], fx["seasonal_kalman_std"], atol=1e-12, rtol=0)
