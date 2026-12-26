import gradio as gr
import plotly.express as px
import plotly.graph_objects as go

from src.filters import MEDAL_TYPES

COLORS = {"Gold": "#D4AF37", "Silver": "#A8A9AD", "Bronze": "#CD7F32"}


def kpis(selection, sports):
    athletes = selection.athletes
    played = set(athletes["disciplines"].explode().dropna())
    if sports:
        played &= set(sports)
    return {
        "Athletes": len(athletes),
        "Countries": athletes["noc"].nunique(),
        "Sports": len(played),
        "Medals": len(selection.medals),
        "Events": len(selection.events),
    }


def kpi_cards(values):
    cards = "".join(
        "<div style='flex:1;min-width:130px;padding:16px;border-radius:10px;"
        "border:1px solid var(--border-color-primary)'>"
        f"<div style='opacity:.7'>{label}</div>"
        f"<div style='font-size:2rem;font-weight:700'>{value if isinstance(value, str) else f'{value:,}'}</div></div>"
        for label, value in values.items()
    )
    return f"<div style='display:flex;flex-wrap:wrap;gap:12px'>{cards}</div>"


def style(figure, title):
    figure.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#888888",
        legend_title_text="",
    )
    figure.update_xaxes(gridcolor="rgba(128,128,128,0.25)", zerolinecolor="rgba(128,128,128,0.4)")
    figure.update_yaxes(gridcolor="rgba(128,128,128,0.25)", zerolinecolor="rgba(128,128,128,0.4)")
    return figure


def empty_figure(title, message="No medals for this selection"):
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font_size=16)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return style(figure, title)


def donut(medals):
    title = "Medal distribution"
    if medals.empty:
        return empty_figure(title)
    counts = medals.groupby("medal_type").size().reindex(MEDAL_TYPES).dropna().reset_index(name="medals")
    figure = px.pie(
        counts, names="medal_type", values="medals", hole=0.55,
        color="medal_type", color_discrete_map=COLORS,
    )
    figure.update_traces(sort=False, textinfo="value+percent")
    return style(figure, title)


def top_countries(medals):
    title = "Top 10 countries"
    if medals.empty:
        return empty_figure(title)
    totals = medals.groupby("country").size().reset_index(name="total")
    top = totals.sort_values(["total", "country"], ascending=[False, True]).head(10)["country"].tolist()
    counts = medals[medals["country"].isin(top)].groupby(["country", "medal_type"]).size().reset_index(name="medals")
    figure = px.bar(
        counts, x="medals", y="country", color="medal_type", orientation="h",
        color_discrete_map=COLORS,
        category_orders={"country": top, "medal_type": MEDAL_TYPES},
        labels={"medals": "Medals", "country": ""},
    )
    return style(figure, title)


def build():
    cards = gr.HTML()
    with gr.Row():
        pie = gr.Plot(show_label=False)
        bar = gr.Plot(show_label=False)
    gr.Markdown(
        "Country and sport filter every figure. Unchecking a medal type also limits athletes to "
        "winners of the checked types. With a country or medal filter, Events counts the events "
        "where a selected medal was won."
    )
    return [cards, pie, bar]


def update(selection, sports):
    return [kpi_cards(kpis(selection, sports)), donut(selection.medals), top_countries(selection.medals)]
