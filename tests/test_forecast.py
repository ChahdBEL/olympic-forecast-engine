import pytest

from src.data import load
from src.predict import inputs_for, predict
from src.tabs import forecast


def test_saved_forecast_is_consistent():
    countries = load("forecast_countries")
    assert (countries["low"] <= countries["high"]).all()
    assert countries["p_top10"].between(0, 1).all()
    assert abs(countries["p_top10"].sum() - 10) < 0.01
    assert load("forecast_rows")["probability"].between(0, 1).all()


def test_prediction_for_known_and_custom_inputs():
    values = inputs_for("ALG", "Athletics")
    result = predict("ALG", "Athletics", values)
    assert 0 <= result["probability"] <= 1
    assert result["low"] <= result["high"]
    assert len(result["reasons"]) == 5
    custom = predict("zzz", "Judo", {**inputs_for("ZZZ", "Judo"), "athletes": 3})
    assert custom["warnings"]
    stronger = predict("ALG", "Athletics", {**values, "medals_prev1": 10, "medals_prev2": 10, "athletes": 40})
    assert stronger["probability"] > result["probability"]


def test_invalid_inputs_are_rejected():
    values = inputs_for("ALG", "Athletics")
    for noc, sport, changes in [("", "Athletics", {}), ("ALG", "Chess", {}), ("ALG", "Athletics", {"athletes": 0}),
                                ("ALG", "Athletics", {"events": None}), ("ALG", "Athletics", {"medals_prev1": -1})]:
        with pytest.raises(ValueError):
            predict(noc, sport, {**values, **changes})


def test_tab_updates_for_filters():
    for nocs, sports in [(None, None), (["ALG"], None), (["ALG"], ["Judo"]), (["ZZZ"], None)]:
        figure, table, rising = forecast.update(nocs, sports)
        assert figure is not None
        assert len(table) <= 100
        assert len(rising) <= 10
    assert "No forecast" in forecast.run_prediction("ALG", "Chess", *([1] * 7), False)[0]
