from src import monitoring
from src.tabs import forecast


def test_drift_is_zero_for_the_same_data_and_high_for_shifted_data():
    edges = monitoring.BINS["athletes"]
    values = [1, 1, 2, 3, 5, 9, 20]
    assert monitoring.psi(values, values, edges) == 0
    assert monitoring.psi(values, [30] * 7, edges) > 0.25


def test_drift_covers_every_monitored_value():
    reference = monitoring.reference_data()
    recent = [{name: 1 for name in monitoring.BINS}] * 20
    scores = monitoring.drift(reference, recent)
    assert len(scores) == len(monitoring.BINS) + 1


def test_prediction_works_when_logging_fails(monkeypatch):
    monkeypatch.delenv("MONITORING", raising=False)

    def broken():
        raise OSError("no network")

    monkeypatch.setattr(monitoring, "has_credentials", broken)
    values = [8, 46, 49, 1, 0, 2, 0, False]
    html, record, _, _ = forecast.run_prediction("ALG", "Athletics", *values)
    assert "chance of at least one medal" in html
    assert record["status"] == "ok" and record["latency_ms"] >= 0
    assert "not available" in forecast.rate(record, "up")[2]
