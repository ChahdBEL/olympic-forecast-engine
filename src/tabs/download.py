import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr

from src.data import ROOT
from src.filters import filter_data
from src.tabs.forecast import display, medal_table

EXPORTS = Path(tempfile.gettempdir()) / "olympic-exports"
KEEP_SECONDS = 3600


def new_folder():
    EXPORTS.mkdir(exist_ok=True)
    for folder in EXPORTS.iterdir():
        if time.time() - folder.stat().st_mtime > KEEP_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)
    return Path(tempfile.mkdtemp(dir=EXPORTS))


def export(nocs, sports, medal_types):
    folder = new_folder()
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
