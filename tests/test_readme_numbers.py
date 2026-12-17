"""The README's result tables must be copies of the measured results files.

Every number in the Day 2 (full series) and Day 3 (held-out) tables is
checked against results/results.csv and results/heldout.csv, rounded to two
decimals; every bold cell must be the best in its column and every column
must have one. If a benchmark is re-run and the README is not updated, this
fails.
"""

import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERIES = ("pm2.5", "TEMP")


def _section(text, heading):
    start = text.index(heading)
    nxt = text.find("\n## ", start + len(heading))
    return text[start: nxt if nxt != -1 else len(text)]


def _tables(section):
    """Yield (metric, {(method, gap): (value, bold)}) in reading order."""
    lines = section.splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.strip() not in ("MAE", "RMSE"):
            continue
        j = i + 1
        while not lines[j].startswith("|"):
            j += 1
        head = [c.strip() for c in lines[j].strip("|").split("|")]
        gaps = [int(h.split("=")[1]) for h in head[1:]]
        cells = {}
        j += 2
        while j < len(lines) and lines[j].startswith("|"):
            row = [c.strip() for c in lines[j].strip("|").split("|")]
            for g, c in zip(gaps, row[1:]):
                cells[(row[0], g)] = (float(c.strip("*")), c.startswith("**"))
            j += 1
        out.append((line.strip(), cells))
    return out


def _csv(name):
    with open(ROOT / "results" / name) as fh:
        return {(r["series"], r["method"], int(r["gap_len"])):
                {"mae": float(r["mae"]), "rmse": float(r["rmse"])}
                for r in csv.DictReader(fh)}


@pytest.mark.parametrize("heading, results", [
    ("## Results (measured 2026-12-16)", "results.csv"),
    ("## Day 3: learned imputer on held-out years", "heldout.csv"),
])
def test_readme_tables_match_results_files(heading, results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tables = _tables(_section(readme, heading))
    measured = _csv(results)
    # order in the README: PM2.5 MAE, PM2.5 RMSE, TEMP MAE, TEMP RMSE
    assert [t[0] for t in tables] == ["MAE", "RMSE", "MAE", "RMSE"]
    n_cells = 0
    for (metric, cells), series in zip(tables, [s for s in SERIES for _ in (0, 1)]):
        key = metric.lower()
        rows = {(m, g) for (s, m, g) in measured if s == series}
        assert set(cells) == rows, (series, metric)
        for (method, gap), (value, bold) in cells.items():
            want = measured[(series, method, gap)][key]
            assert value == round(want, 2), (series, metric, method, gap)
            best = min(measured[(series, m, gap)][key] for (m, g) in rows if g == gap)
            if bold:  # a bold cell is the best in its column (csv has 6 decimals)
                assert abs(want - best) < 1e-6, (series, metric, method, gap)
            n_cells += 1
        # every column has a bold cell (ties may be bolded once, e.g. the
        # local level and linear interpolation agree to 6 decimals)
        for gap in {g for (_, g) in cells}:
            assert any(b for (m, g), (_, b) in cells.items() if g == gap), (series, metric, gap)
    assert n_cells > 0
