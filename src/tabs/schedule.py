import gradio as gr
import pandas as pd
import plotly.express as px

from src.data import ROOT, load
from src.tabs.overview import COLORS, empty_figure, style
from src.theme import TRACK_MID

ALL = "All Games"
COORDS = ROOT / "data" / "venue_coords.csv"
NO_SESSIONS = "No sessions for this selection"


def day_choices():
    days = load("schedule")["start_date"].dt.strftime("%Y-%m-%d")
    return [ALL] + sorted(days.unique())


def timeline(sessions, day):
    title = "Schedule" if day == ALL else f"Sessions on {day} (Paris time)"
    table = sessions.copy()
    table["start"] = table["start_date"].dt.tz_localize(None)
    table["end"] = table["end_date"].dt.tz_localize(None)
    table["venue_name"] = table["venue_name"].fillna("Not available")
    if day != ALL:
        table = table[table["start_date"].dt.strftime("%Y-%m-%d") == day]
    if table.empty:
        return empty_figure(title, NO_SESSIONS)
    if day == ALL:
        table = table.groupby("discipline").agg(
            start=("start", "min"), end=("end", "max"), sessions=("event", "size")
        ).reset_index()
        table["end"] = table["end"].where(table["end"] > table["start"], table["start"] + pd.Timedelta("5min"))
        figure = px.timeline(table, x_start="start", x_end="end", y="discipline", hover_data=["sessions"])
    else:
        table["end"] = table["end"].where(table["end"] > table["start"], table["start"] + pd.Timedelta("5min"))
        table["type"] = table["event_medal"].map({0: "Other", 1: "Final", 3: "Bronze match"})
        figure = px.timeline(
            table, x_start="start", x_end="end", y="discipline", color="type",
            color_discrete_map={"Other": TRACK_MID, "Final": COLORS["Gold"], "Bronze match": COLORS["Bronze"]},
            hover_data=["event", "phase", "venue_name"],
        )
    rows = table["discipline"].nunique()
    figure.update_yaxes(autorange="reversed", title="")
    figure.update_layout(height=max(350, 24 * rows + 120))
    return style(figure, title)


def venue_map(sessions):
    title = "Competition venues"
    if not COORDS.exists():
        return empty_figure(title, "Venue coordinates have not been added yet")
    counts = sessions.groupby("venue_name").size().rename("sessions").reset_index()
    places = counts.merge(pd.read_csv(COORDS), left_on="venue_name", right_on="venue")
    if places.empty:
        return empty_figure(title, NO_SESSIONS)
    figure = px.scatter_map(
        places, lat="lat", lon="lon", size="sessions", hover_name="venue",
        hover_data={"lat": False, "lon": False, "sessions": True},
        center={"lat": 48.86, "lon": 2.35}, zoom=9, size_max=22,
    )
    figure.update_layout(map_style="open-street-map", height=520, margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return style(figure, title)


def build():
    day = gr.Dropdown(day_choices(), value=ALL, label="Day")
    gantt = gr.Plot(show_label=False)
    venues = gr.Plot(show_label=False)
    gr.Markdown(
        "The schedule has no country column: a country filter shows sessions in disciplines that country "
        "entered, not confirmed participation. With medal types unchecked, only medal sessions are shown. "
        "Some venues are far from Paris: zoom out to see them."
    )
    return day, [gantt, venues]


def update(selection, day):
    return [timeline(selection.sessions, day), venue_map(selection.sessions)]
