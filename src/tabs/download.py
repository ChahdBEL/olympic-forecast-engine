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
    return gr.update(value=[str(medals), str(forecast)], visible=True)


def build(filters):
    button = gr.Button("Download filtered data (CSV)", icon=str(ROOT / "assets" / "icons" / "download.svg"))
    files = gr.File(file_count="multiple", visible=False, label="Files")
    button.click(export, filters, files)
    for item in filters:
        item.change(lambda: gr.update(value=None, visible=False), None, files)
