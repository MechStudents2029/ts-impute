"""Loader / downloader tests that run offline (no network in CI)."""

import hashlib
import io
import zipfile

import numpy as np
import pytest

from ts_impute import data

HEADER = "No,year,month,day,hour,pm2.5,DEWP,TEMP,PRES,cbwd,Iws,Is,Ir\n"
ROWS = (
    "1,2010,1,1,0,NA,-21,-11,1021,NW,1.79,0,0\n"
    "2,2010,1,1,1,129,-16,-4,1020,SE,1.79,0,0\n"
    "3,2010,1,1,2,148,-15,-4,1020,SE,2.68,0,0\n"
)


def _write_csv(tmp_path):
    p = tmp_path / data.CSV_NAME
    p.write_text(HEADER + ROWS)
    return p


def test_load_parses_na_as_nan(tmp_path):
    cols = data.load(_write_csv(tmp_path))
    assert set(cols) == set(data.NUMERIC_COLUMNS)
    assert np.isnan(cols["pm2.5"][0])
    np.testing.assert_array_equal(cols["pm2.5"][1:], [129.0, 148.0])
    np.testing.assert_array_equal(cols["TEMP"], [-11.0, -4.0, -4.0])
    assert all(v.dtype == float and v.shape == (3,) for v in cols.values())


def test_download_skips_when_file_present(tmp_path, monkeypatch):
    _write_csv(tmp_path)

    def boom(*a, **k):
        raise AssertionError("should not hit the network")

    monkeypatch.setattr(data.urllib.request, "urlopen", boom)
    assert data.download(tmp_path) == tmp_path / data.CSV_NAME


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _zip_bytes(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(data.CSV_NAME, payload)
    return buf.getvalue()


def test_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    blob = _zip_bytes(b"not the real file")
    monkeypatch.setattr(data.urllib.request, "urlopen",
                        lambda *a, **k: _FakeResponse(blob))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        data.download(tmp_path)
    assert not (tmp_path / data.CSV_NAME).exists()


def test_download_writes_verified_file(tmp_path, monkeypatch):
    payload = (HEADER + ROWS).encode()
    monkeypatch.setattr(data, "CSV_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(data.urllib.request, "urlopen",
                        lambda *a, **k: _FakeResponse(_zip_bytes(payload)))
    path = data.download(tmp_path / "nested")
    assert path.read_bytes() == payload
