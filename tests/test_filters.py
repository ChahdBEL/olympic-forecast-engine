from src.data import load
from src.filters import filter_data
from src.tabs import overview


def values(nocs=None, sports=None, medal_types=None):
    return overview.kpis(filter_data(nocs, sports, medal_types), sports)


def test_no_filter():
    assert values() == {"Athletes": 11113, "Countries": 206, "Sports": 45, "Medals": 1044, "Events": 329}


def test_one_country():
    result = values(["ALG"])
    assert result["Countries"] == 1
    assert result["Medals"] == 3


def test_medal_type_limits_athletes():
    selection = filter_data(["ALG"], None, ["Gold"])
    assert len(selection.medals) == 2
    assert set(selection.athletes.code) <= set(load("medallists").athlete_code)


def test_country_without_medals():
    medal_nocs = set(load("medals").noc)
    noc = sorted(set(load("athletes").noc) - medal_nocs)[0]
    selection = filter_data([noc])
    assert selection.medals.empty
    assert len(selection.athletes) > 0
    overview.update(selection, None)


def test_no_medal_type_is_empty():
    selection = filter_data(medal_types=[])
    assert set(values(medal_types=[]).values()) == {0}
    overview.update(selection, None)
