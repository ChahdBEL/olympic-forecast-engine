import gradio as gr
import pandas as pd

from src.data import load
from src.filters import MEDAL_TYPES

MEDAL_STAGE = r"Medal|For (?:Gold|Bronze)|^Final(?:$| Results$| A$| -)|(?:Individual|Team) Final$|^Cross-country$"
LIMIT = 300
COLUMNS = {
    "date": "Date", "sport": "Sport", "round": "Round", "name": "Competitor", "noc": "NOC", "result": "Result",
    "opponent": "Opponent", "opponent_noc": "Opp. NOC", "opponent_result": "Opp. result", "rank": "Rank",
}


def medal_rows(table):
    stage = table["stage"].fillna("")
    return stage.str.contains(MEDAL_STAGE) | (stage == table["round"])


def select(nocs, sports, medal_types):
    table = load("results")
    restricted = set(medal_types if medal_types is not None else MEDAL_TYPES) != set(MEDAL_TYPES)
    if not medal_types and medal_types is not None:
        return table.iloc[0:0]
    if sports:
        table = table[table["sport"].isin(sports)]
    if nocs:
        table = table[table["noc"].isin(nocs) | table["opponent_noc"].isin(nocs)]
    if restricted or not (sports or nocs):
        table = table[medal_rows(table)]
        if restricted and "Bronze" not in medal_types:
            table = table[~table["stage"].fillna("").str.contains("Bronze")]
    return table


def display(table):
    shown = table.head(LIMIT)[list(COLUMNS)].rename(columns=COLUMNS)
    shown["Rank"] = shown["Rank"].map(lambda value: "" if pd.isna(value) else str(int(value)))
    return shown.astype(object).fillna("")


def update(nocs, sports, medal_types):
    table = select(nocs, sports, medal_types)
    if table.empty:
        note = "No results for this selection. Press Reset filters or choose another sport or country."
    else:
        note = f"Showing {min(len(table), LIMIT)} of {len(table)} rows."
        if not (sports or nocs):
            note += " Choose a sport or a country in the sidebar to see every round; only finals and medal matches are shown now."
    return [note, display(table)]


def build():
    note = gr.Markdown()
    table = gr.Dataframe(
        interactive=False, label="Paris 2024 results", elem_classes="swipe", wrap=True, max_height=600,
        column_widths=["95px", "110px", "150px", "160px", "60px", "80px", "160px", "85px", "90px", "60px"],
    )
    return [note, table]
