import gradio as gr
import pandas as pd
import plotly.express as px

from src.data import ROOT
from src.filters import MEDAL_TYPES
from src.tabs.overview import COLORS, empty_figure, style
from src.theme import SCALE


def with_geography(medals):
    geography = pd.read_csv(ROOT / "data" / "noc_countries.csv")[["noc", "iso3", "continent"]]
    return medals.merge(geography, on="noc", how="left")


def country_totals(medals):
    counts = pd.crosstab([medals["noc"], medals["country"]], medals["medal_type"])
    counts = counts.reindex(columns=MEDAL_TYPES, fill_value=0)
    counts["Total"] = counts.sum(axis=1)
    return counts.reset_index().sort_values(["Total", "Gold", "country"], ascending=[False, False, True])


def world_map(medals):
    title = "Medals by country"
    mapped = medals.dropna(subset=["iso3"])
    if mapped.empty:
        return empty_figure(title)
    totals = country_totals(mapped).merge(mapped[["noc", "iso3"]].drop_duplicates(), on="noc")
    figure = px.choropleth(
        totals, locations="iso3", color="Total", hover_name="country",
        hover_data={"iso3": False, "Gold": True, "Silver": True, "Bronze": True, "Total": True},
        color_continuous_scale=SCALE,
    )
    figure.update_geos(
        projection_type="natural earth", showframe=False, resolution=50,
        bgcolor="rgba(0,0,0,0)", showland=True, landcolor="rgba(128,128,128,0.25)",
    )
    figure.update_layout(height=480, margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return style(figure, title)


def hierarchy(medals):
    title = "Continent, country and sport"
    if medals.empty:
        return empty_figure(title)
    counts = medals.groupby(["continent", "country", "sport"]).size().reset_index(name="medals")
    figure = px.sunburst(counts, path=[px.Constant("World"), "continent", "country", "sport"], values="medals")
    figure.update_traces(maxdepth=3, hovertemplate="%{label}<br>%{value} medals<extra></extra>")
    figure.update_layout(height=520)
    return style(figure, title)


def grouped_bars(medals, column, order, title):
    counts = medals[medals[column].isin(order)].groupby([column, "medal_type"]).size().reset_index(name="medals")
    figure = px.bar(
        counts, x=column, y="medals", color="medal_type", barmode="group",
        color_discrete_map=COLORS,
        category_orders={column: order, "medal_type": MEDAL_TYPES},
        labels={"medals": "Medals", column: ""},
    )
    return style(figure, title)


def continent_bars(medals):
    title = "Comparison by continent"
    if medals.empty:
        return empty_figure(title)
    order = medals["continent"].value_counts().index.tolist()
    return grouped_bars(medals, "continent", order, title)


def country_bars(medals, nocs):
    limit = 10 if nocs else 5
    title = "Selected countries" if nocs else "Top 5 countries"
    if medals.empty:
        return empty_figure(title)
    order = country_totals(medals).head(limit)["country"].tolist()
    return grouped_bars(medals, "country", order, title)


def build():
    geo = gr.Plot(show_label=False)
    tree = gr.Plot(show_label=False)
    with gr.Row():
        continents = gr.Plot(show_label=False)
        countries = gr.Plot(show_label=False)
    gr.Markdown(
        "Click a segment of the circle chart to drill down. AIN and EOR belong to no country, "
        "so they are not on the map. With country filters, the comparison shows up to 10 of them."
    )
    return [geo, tree, continents, countries]


def update(selection, nocs):
    medals = with_geography(selection.medals)
    return [world_map(medals), hierarchy(medals), continent_bars(medals), country_bars(medals, nocs)]
