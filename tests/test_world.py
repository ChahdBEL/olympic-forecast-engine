from src.filters import filter_data
from src.tabs import world


def test_every_medal_has_a_continent():
    assert world.with_geography(filter_data().medals)["continent"].notna().all()


def test_totals_match_medals():
    medals = filter_data().medals
    assert world.country_totals(medals)["Total"].sum() == len(medals) == 1044


def test_figures_build_for_every_kind_of_selection():
    cases = [(None, None), (["ALG"], None), (["AIN"], None), (None, ["Judo"])]
    for nocs, sports in cases:
        assert len(world.update(filter_data(nocs, sports), nocs)) == 4
    assert len(world.update(filter_data(None, None, []), None)) == 4
