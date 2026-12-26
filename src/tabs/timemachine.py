import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data import load
from src.tabs.overview import empty_figure, style

YEARS = [("2024 - final test", 2024), ("2020 - validation", 2020), ("2016 - validation", 2016)]


def totals(year, nocs, sports):
    table = load("backtest")
    table = table[table["year"] == year]
    if sports:
        table = table[table["sport"].isin(sports)]
    table = table.groupby("noc", as_index=False)[["actual", "expected"]].sum()
    if nocs:
        table = table[table["noc"].isin(nocs)]
    table["difference"] = table["actual"] - table["expected"]
    return table


def chart(table, year):
    title = f"Predicted and actual medals, {year}"
    if table.empty:
        return empty_figure(title, "No data for this selection")
    figure = px.scatter(table, x="expected", y="actual", hover_name="noc",
                        labels={"expected": "Predicted", "actual": "Actual"})
    limit = float(max(table["expected"].max(), table["actual"].max(), 1))
    figure.add_trace(go.Scatter(x=[0, limit], y=[0, limit], mode="lines", name="Perfect forecast",
                                line={"dash": "dash", "color": "#9AA0A6"}))
    return style(figure, title)


def performers(table, over):
    chosen = table.sort_values("difference", ascending=not over)
    chosen = chosen[chosen["difference"] > 0] if over else chosen[chosen["difference"] < 0]
    return pd.DataFrame({
        "NOC": chosen["noc"], "Actual": chosen["actual"], "Predicted": chosen["expected"].round(1),
        "Difference": chosen["difference"].round(1),
    }).head(10)


def update(year, nocs, sports):
    table = totals(year, nocs, sports)
    error = "No data for this selection." if table.empty else (
        f"Average error per country: **{table['difference'].abs().mean():.2f} medals** over {len(table)} countries.")
    return [error, chart(table, year), performers(table, True), performers(table, False)]


def build():
    gr.Markdown(
        "What would the model have said before the Games? Each year is predicted by a model trained only on earlier "
        "Games. 2024 is the only true test: 2016 and 2020 were used to choose the model's settings. The model predicts total medals, so the medal type filter does not apply here."
    )
    year = gr.Dropdown(YEARS, value=2024, label="Games")
    error = gr.Markdown()
    plot = gr.Plot(show_label=False)
    with gr.Row():
        over = gr.Dataframe(interactive=False, label="Over-performers (more medals than predicted)")
        under = gr.Dataframe(interactive=False, label="Under-performers (fewer medals than predicted)")
    return year, [error, plot, over, under]
