import os
import time

import pytest

from src import monitoring
from src.predict import inputs_for, predict
from src.tabs import download, forecast


def test_free_text_is_not_logged(monkeypatch):
    monkeypatch.setenv("MONITORING", "off")
    values = inputs_for("ALG", "Athletics")
    record = monitoring.log_prediction("Jane 0550000000", "my address", values, None, 1.0)
    assert record["noc"] == "OTHER" and record["sport"] == "OTHER"
    record = monitoring.log_prediction("alg ", "Athletics", values, None, 1.0)
    assert record["noc"] == "ALG" and record["sport"] == "Athletics"
    assert record["model_version"].startswith("medal-model+")


@pytest.mark.parametrize("changes", [
    {"events": 1e9}, {"events": float("inf")}, {"athletes": 1e6}, {"athletes": float("nan")},
    {"delegation": 1e9}, {"medals_prev1": 1e12},
])
def test_impossible_numbers_are_rejected(changes):
    values = inputs_for("ALG", "Athletics")
    with pytest.raises(ValueError):
        predict("ALG", "Athletics", {**values, **changes})


def test_logging_is_rate_limited():
    limiter = monitoring.RateLimit(3, 60)
    assert [limiter.allow(now) for now in [0, 1, 2, 3, 61]] == [True, True, True, False, True]


def test_old_export_folders_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "EXPORTS", tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    (old / "file.csv").write_text("x")
    past = time.time() - 7200
    os.utime(old, (past, past))
    download.export([], [], ["Gold"])
    assert not old.exists() and len(list(tmp_path.iterdir())) == 1
