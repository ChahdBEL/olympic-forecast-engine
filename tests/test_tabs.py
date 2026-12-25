import gradio as gr
import pandas as pd

from src import photos
from src.data import load
from src.filters import filter_data
from src.tabs import athletes, schedule


def test_search_ignores_case_and_word_order():
    everyone = load("athletes")
    name = everyone.iloc[0]["name"]
    reversed_query = " ".join(reversed(name.lower().split()))
    assert name in set(athletes.matches(everyone, reversed_query)["name"])


def test_card_shows_missing_values(monkeypatch):
    monkeypatch.setattr(athletes, "find_photo", lambda *args: None)
    missing = load("athletes").query("weight != weight").iloc[0]
    assert "Not available" in athletes.card(missing["code"])


def test_photo_needs_name_birth_date_and_sport():
    born = pd.Timestamp("1999-05-05")
    page = {"title": "Jane Doe", "extract": "Jane Doe (born 5 May 1999) is an Algerian judoka in judo."}
    assert photos.same_person(page, "Jane Doe", born, ["Judo"])
    assert not photos.same_person(page, "Jane Doe", pd.Timestamp("1998-05-05"), ["Judo"])
    assert not photos.same_person(page, "Jane Doe", born, ["Swimming"])
    assert not photos.same_person(page, "Mary Smith", born, ["Judo"])


def test_network_failure_gives_no_photo(monkeypatch):
    def fail(query):
        raise OSError

    monkeypatch.setattr(photos, "search", fail)
    assert photos.find_photo("Jane Doe", pd.Timestamp("1999-05-05"), ["Judo"]) is None


def test_session_filters():
    everything = filter_data().sessions
    finals = filter_data(medal_types=["Gold"]).sessions
    assert len(everything) == len(load("schedule"))
    assert set(finals.event_medal) == {1}
    assert set(filter_data(sports=["Judo"]).sessions.discipline) == {"Judo"}
    assert filter_data(medal_types=[]).sessions.empty


def test_tabs_build_for_empty_and_small_selections():
    for selection in [filter_data(["ALG"]), filter_data(medal_types=[])]:
        assert len(athletes.update(selection, None, "")) == 4
        assert len(schedule.update(selection, schedule.ALL)) == 2
        assert schedule.timeline(selection.sessions, "2024-08-03") is not None


def test_every_scheduled_venue_has_coordinates():
    coords = pd.read_csv(schedule.COORDS)
    assert set(load("schedule")["venue_name"].dropna()) <= set(coords["venue"])
    assert coords["venue"].is_unique
    assert coords["lat"].between(-18, 51).all() and coords["lon"].between(-150, 8).all()


def test_athlete_picker_accepts_a_selection_replaced_by_a_newer_search():
    with gr.Blocks():
        _, outputs = athletes.build()
    picker = outputs[0]
    picker.choices = [("Newer result", 1545688)]
    assert picker.preprocess(1909107) == 1909107
    assert "Search and select" in athletes.card("not a code")
