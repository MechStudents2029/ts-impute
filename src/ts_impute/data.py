"""Downloader + loader for the UCI Beijing PM2.5 dataset (no key, no login).

Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H. and
Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather
impact, APEC and winter heating. Proc. R. Soc. A 471: 20150257.
UCI Machine Learning Repository, dataset 381, CC BY 4.0.
https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data

Hourly readings from the US Embassy in Beijing, 2010-01-01 00:00 to
2014-12-31 23:00 (43,824 rows). `pm2.5` has real sensor dropouts (NA);
the weather columns (DEWP, TEMP, PRES, Iws, ...) are complete.
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"
CSV_NAME = "PRSA_data_2010.1.1-2014.12.31.csv"
CSV_SHA256 = "4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c"
NUMERIC_COLUMNS = ("pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir")


def download(data_dir="data", force=False):
    """Download and unzip the CSV into `data_dir`; verify its SHA-256."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / CSV_NAME
    if path.exists() and not force:
        return path
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        raw = zf.read(CSV_NAME)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != CSV_SHA256:
        raise RuntimeError(f"checksum mismatch for {CSV_NAME}: {digest}")
    path.write_bytes(raw)
    return path


def load(path):
    """Load the CSV into a dict of float arrays (NA -> NaN), in time order."""
    cols = {name: [] for name in NUMERIC_COLUMNS}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for name in NUMERIC_COLUMNS:
                v = row[name]
                cols[name].append(np.nan if v in ("NA", "") else float(v))
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def load_beijing_pm25(data_dir="data"):
    """Download if needed, then load."""
    return load(download(data_dir))
