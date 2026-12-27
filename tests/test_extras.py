from src.data import load
from src.filters import MEDAL_TYPES, country_choices
from src.tabs import download, results, spotlight, timemachine


def test_matches_are_merged_into_one_row():
    table = load("results")
    handball = table[table["sport"] == "Handball"]
    assert handball["opponent"].notna().all()
    assert len(handball) * 2 == 152


def test_results_follow_filters():
    everything = results.select(None, None, MEDAL_TYPES)
    assert results.medal_rows(everything).all()
    assert set(everything["sport"]) == set(load("results")["sport"])
    algeria = results.select(["ALG"], ["Judo"], MEDAL_TYPES)
    assert ((algeria["noc"] == "ALG") | (algeria["opponent_noc"] == "ALG")).all() and len(algeria)
    assert results.select(None, ["Judo"], []).empty
    assert not results.select(None, ["Judo"], ["Gold"])["stage"].str.contains("Bronze").any()
    for nocs in [None, ["ZZZ"]]:
        note, table = results.update(nocs, None, MEDAL_TYPES)
        assert len(table) <= results.LIMIT


def test_spotlight_and_duel():
    assert "Athletes 2024" in spotlight.spotlight_cards()
    countries = [code for _, code in country_choices()]
    for first, second, sports in [("ALG", "MAR", None), ("ALG", "USA", ["Judo"]), ("ALG", "ALG", None),
                                  ("ALG", None, None), (countries[0], "AIN", None)]:
        assert len(spotlight.duel(first, second, sports)) == 3
    for medal_types in [["Gold"], []]:
        assert len(spotlight.duel("ALG", "MAR", None, medal_types)) == 3


def test_time_machine_matches_the_reported_test_error():
    backtest = load("backtest")
    assert set(backtest["year"]) == {2016, 2020, 2024}
    table = timemachine.totals(2024, None, None)
    assert abs(table["difference"].abs().mean() - 1.227) < 0.05
    assert timemachine.update(2020, ["ZZZ"], None)[0].startswith("No data")


def test_download_writes_two_files():
    updates = download.export(["ALG"], None, MEDAL_TYPES)
    assert [update["value"].endswith(".csv") for update in updates] == [True, True]
