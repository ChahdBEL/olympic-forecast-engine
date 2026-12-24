import os

import gradio as gr
import pandas as pd

from src.data import PROCESSED

athletes = pd.read_csv(PROCESSED / "athletes.csv")
medals = pd.read_csv(PROCESSED / "medals.csv")

countries = sorted(athletes["noc"].dropna().unique())
sports = sorted(medals["sport"].dropna().unique())
medal_types = ["Gold", "Silver", "Bronze"]
tabs = ["Overview", "Global & Continental", "Athletes", "Schedule & Venues", "Forecast"]

with gr.Blocks(title="Olympic Forecast Engine") as demo:
    with gr.Sidebar():
        gr.Markdown("## Filters")
        gr.Dropdown(countries, multiselect=True, label="Country (NOC)")
        gr.Dropdown(sports, multiselect=True, label="Sport")
        gr.CheckboxGroup(medal_types, value=medal_types, label="Medal type")

    gr.Markdown("# Olympic Forecast Engine")
    for name in tabs:
        with gr.Tab(name):
            gr.Markdown("Coming soon.")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
