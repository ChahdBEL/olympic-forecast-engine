import pandas as pd

from src import models
from src.data import load
from src.features import FEATURES, KEYS, add_features, model_table


def row(table, year, noc, sport):
    return table[(table["year"] == year) & (table["noc"] == noc) & (table["sport"] == sport)].iloc[0]


def test_features_do_not_use_the_results_of_the_same_games():
    panel = load("panel")
    altered = panel.copy()
    altered.loc[altered["year"] >= 2020, ["gold", "silver", "bronze", "medals"]] = 99
    before = add_features(panel).query("year == 2020")[FEATURES[:-1]]
    after = add_features(altered).query("year == 2020")[FEATURES[:-1]]
    pd.testing.assert_frame_equal(before, after)


def test_previous_edition_and_hosts():
    panel = load("panel")
    table = add_features(panel)
    assert row(table, 2024, "USA", "Swimming")["medals_prev1"] == row(panel, 2020, "USA", "Swimming")["medals"]
    assert row(table, 2020, "USA", "Swimming")["medals_prev1"] == row(panel, 2016, "USA", "Swimming")["medals"]
    assert row(table, 2024, "FRA", "Judo")["host"] == 1
    assert row(table, 2024, "USA", "Judo")["next_host"] == 1


def test_model_rows_have_entrants_and_no_missing_features():
    table = model_table(load("panel"))
    assert table["year"].min() == 1996
    assert (table["athletes"] > 0).all()
    assert not table[FEATURES].isna().any().any()
    assert not table.duplicated(KEYS).any()


def test_scaling_matches_available_medals():
    panel = load("panel")
    table = model_table(panel).query("year == 2020")
    scaled = models.scale_to_available(table, table["athletes"].to_numpy(dtype=float), panel, 2020)
    judo = scaled[(table["sport"] == "Judo").to_numpy()].sum()
    assert round(judo) == 60
