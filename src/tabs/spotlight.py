import gradio as gr
import pandas as pd
import plotly.express as px

from src.data import load
from src.filters import country_choices
from src.tabs.overview import COLORS, empty_figure, kpi_cards, style

SPOTLIGHT = "ALG"


def country_name(noc):
    for label, code in country_choices():
        if code == noc:
            return label
    return noc


def history(nocs, sports=None, medal_types=None):
    panel = load("panel")
    table = panel[panel["noc"].isin(nocs)]
    if sports:
        table = table[table["sport"].isin(sports)]
    table = table.groupby(["year", "noc"], as_index=False)[["gold", "silver", "bronze", "medals", "athletes"]].sum()
    if medal_types is not None:
        table["medals"] = table[[medal.lower() for medal in medal_types]].sum(axis=1)
    return table


def forecast_for(noc):
    table = load("forecast_countries")
    found = table[table["noc"] == noc]
    return None if found.empty else found.iloc[0]


def spotlight_cards():
    last = history([SPOTLIGHT]).query("year == 2024").iloc[0]
    ahead = forecast_for(SPOTLIGHT)
    cards = {
        "Athletes 2024": int(last["athletes"]), "Gold": int(last["gold"]), "Silver": int(last["silver"]),
        "Bronze": int(last["bronze"]),
        "Expected 2028": f"{ahead['expected']:.1f}",
        "80% range 2028": f"{ahead['low']:.0f} - {ahead['high']:.0f}",
    }
    return kpi_cards(cards)


def spotlight_history():
    table = history([SPOTLIGHT]).melt("year", ["gold", "silver", "bronze"], "medal", "count")
    table["medal"] = table["medal"].str.title()
    figure = px.bar(table, x="year", y="count", color="medal", color_discrete_map=COLORS,
                    labels={"year": "", "count": "Medals"})
    figure.update_xaxes(type="category")
    return style(figure, "Algeria: medals by Games")


def spotlight_chances():
    table = load("forecast_rows")
    top = table[table["noc"] == SPOTLIGHT].nlargest(8, "probability")
    figure = px.bar(top, x="probability", y="sport", orientation="h",
                    labels={"probability": "Medal chance", "sport": ""})
    figure.update_xaxes(tickformat=".0%")
    figure.update_yaxes(autorange="reversed")
    return style(figure, "Algeria: best chances in LA 2028")


def duel(first, second, sports, medal_types=None):
    if not first or not second or first == second:
        message = "Choose two different countries"
        return [empty_figure("Medals by Games", message), empty_figure("Paris 2024 by sport", message), pd.DataFrame()]
    nocs = [first, second]
    trend = history(nocs, sports, medal_types)
    if trend.empty:
        line = empty_figure("Medals by Games", "No data for this selection")
    else:
        line = px.line(trend, x="year", y="medals", color="noc", markers=True, labels={"year": "", "medals": "Medals"})
        line.update_xaxes(dtick=4)
        line = style(line, "Medals by Games")

    panel = load("panel")
    games = panel[(panel["year"] == 2024) & panel["noc"].isin(nocs)].copy()
    if medal_types is not None:
        games["medals"] = games[[medal.lower() for medal in medal_types]].sum(axis=1)
    games = games[games["medals"] > 0]
    if sports:
        games = games[games["sport"].isin(sports)]
    if games.empty:
        bars = empty_figure("Paris 2024 by sport")
    else:
        bars = px.bar(games, x="medals", y="sport", color="noc", barmode="group", orientation="h",
                      labels={"medals": "Medals", "sport": ""})
        bars.update_layout(height=max(400, 30 * games["sport"].nunique() + 120))
        bars = style(bars, "Paris 2024 by sport")

    last = history(nocs, sports).query("year == 2024").set_index("noc")
    summary = {"Measure": ["Athletes 2024", "Gold 2024", "Silver 2024", "Bronze 2024", "Medals 2024",
                           "Expected 2028 (all sports)", "80% range 2028", "Chance of top 10 in 2028"]}
    for noc in nocs:
        values = [int(last[column].get(noc, 0)) for column in ["athletes", "gold", "silver", "bronze", "medals"]]
        ahead = forecast_for(noc)
        if ahead is None:
            values += ["Not forecast"] * 3
        else:
            values += [f"{ahead['expected']:.1f}", f"{ahead['low']:.0f} - {ahead['high']:.0f}", f"{ahead['p_top10']:.0%}"]
        summary[country_name(noc)] = [str(value) for value in values]
    return [line, bars, pd.DataFrame(summary)]


def build():
    gr.Markdown("## Algeria spotlight")
    cards = gr.HTML(spotlight_cards())
    with gr.Row():
        gr.Plot(spotlight_history(), show_label=False)
        gr.Plot(spotlight_chances(), show_label=False)
    gr.Markdown("## Country duel\nThe sport and medal filters in the sidebar apply to the duel.")
    with gr.Row():
        first = gr.Dropdown(country_choices(), value="ALG", label="First country")
        second = gr.Dropdown(country_choices(), value="MAR", label="Second country")
    summary = gr.Dataframe(interactive=False, label="Side by side", wrap=True, elem_classes="fit")
    with gr.Row():
        line = gr.Plot(show_label=False)
        bars = gr.Plot(show_label=False)
    return [first, second], [line, bars, summary]
