import numpy as np

from ts_impute.benchmark import run, to_markdown
from ts_impute.methods import linear_interpolation, mean_fill


def test_run_on_linear_series_gives_zero_error_for_linear():
    x = np.linspace(0, 100, 2000)
    rows = run(x, gap_lengths=(1, 10), seeds=range(2), n_gaps=5,
               methods={"linear": linear_interpolation, "mean": mean_fill})
    lin = [r for r in rows if r["method"] == "linear"]
    assert len(rows) == 4
    assert all(r["mae"] < 1e-9 and r["rmse"] < 1e-9 for r in lin)
    assert all(r["n_points"] == 2 * 5 * r["gap_len"] for r in rows)


def test_markdown_bolds_best():
    rows = [
        {"gap_len": 1, "method": "a", "mae": 1.0},
        {"gap_len": 1, "method": "b", "mae": 2.0},
    ]
    md = to_markdown(rows, "mae")
    assert "| a | **1.00** |" in md and "| b | 2.00 |" in md


def test_methods_for_drops_log_models_on_negative_series():
    from ts_impute.benchmark import ALL_METHODS, methods_for

    neg = methods_for(np.array([-1.0, 0.0, 2.0]))
    pos = methods_for(np.array([0.0, 1.0, np.nan, 2.0]))  # zero is fine (log1p)
    assert "kalman_local_level_log" not in neg
    assert "kalman_local_level_log" in pos
    assert set(pos) == set(ALL_METHODS)
