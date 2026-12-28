from src.tabs import about, forecast


def test_about_figures_match_saved_reports():
    assert len(about.baselines()) == 3
    assert about.gracenote()["actual"].notna().all()
    assert len(about.misses()) == 10
    table = about.calibration()
    assert table["observed"].between(0, 1).all()


def test_breakthroughs_follow_filters():
    rising = forecast.breakthroughs(["ALG"], None)
    assert set(rising["Country"]) == {"Algeria"}
    assert forecast.breakthroughs(["ZZZ"], None).empty
