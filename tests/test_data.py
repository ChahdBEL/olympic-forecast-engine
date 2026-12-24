import pandas as pd
import pytest

from src.data import KEYS, PARIS, ROOT, load


@pytest.fixture(scope="module")
def panel():
    return load("panel")


@pytest.mark.parametrize("year,total", [(2004, 926), (2012, 960), (2016, 972), (2020, 1080), (2024, 1044)])
def test_medal_totals(panel, year, total):
    assert panel.loc[panel.year == year, "medals"].sum() == total


def test_one_row_per_year_noc_sport(panel):
    assert not panel.duplicated(KEYS).any()


def test_medals_require_entrants(panel):
    assert panel.loc[panel.year >= 1996].query("medals > 0 and athletes == 0").empty


def test_indonesia_2024(panel):
    assert panel.query("year == 2024 and noc == 'INA'").medals.sum() == 3


@pytest.mark.skipif(not (PARIS / "medals_total.csv").exists(), reason="raw data not downloaded")
def test_2024_country_totals_match_official_table(panel):
    official = pd.read_csv(PARIS / "medals_total.csv").set_index("country_code").Total
    official["INA"] += 1
    ours = panel[panel.year == 2024].groupby("noc").medals.sum()
    pd.testing.assert_series_equal(
        ours[ours > 0].sort_index(), official.sort_index(), check_names=False
    )


def test_zero_body_measures_are_missing():
    athletes = load("athletes")
    assert not (athletes[["height", "weight"]] == 0).any().any()


def test_every_session_venue_is_known():
    assert set(load("schedule").venue_name.dropna()) <= set(load("venues").venue)


def test_every_paris_noc_is_mapped():
    mapped = set(pd.read_csv(ROOT / "data" / "noc_countries.csv").noc)
    assert set(load("athletes").noc) <= mapped
    assert set(load("medals").noc) <= mapped
