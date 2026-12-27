import tempfile
from pathlib import Path

import gradio as gr

from src.data import ROOT
from src.filters import filter_data
from src.tabs.forecast import display, medal_table


def export(nocs, sports, medal_types):
    folder = Path(tempfile.mkdtemp())
    medals = folder / "paris2024_medals.csv"
    filter_data(nocs, sports, medal_types).medals.to_csv(medals, index=False)
    forecast = folder / "la2028_forecast.csv"
    display(medal_table(nocs, sports), sports).to_csv(forecast, index=False)
    return gr.update(value=str(medals), visible=True), gr.update(value=str(forecast), visible=True)


def build(filters):
    icon = str(ROOT / "assets" / "icons" / "download.svg")
    button = gr.Button("Prepare CSV files", icon=icon)
    medals = gr.DownloadButton("Medals (CSV)", visible=False)
    forecast = gr.DownloadButton("Forecast (CSV)", visible=False)
    files = [medals, forecast]
    button.click(export, filters, files)
    for item in filters:
        item.change(lambda: [gr.update(value=None, visible=False)] * 2, None, files)
