import os

import gradio as gr

from src.filters import MEDAL_TYPES, country_choices, filter_data, sport_choices
from src.tabs import overview, world

pending = ["Athletes", "Schedule & Venues", "Forecast"]


def refresh(nocs, sports, medal_types):
    selection = filter_data(nocs, sports, medal_types)
    return overview.update(selection, sports) + world.update(selection, nocs)


with gr.Blocks(title="Olympic Forecast Engine") as demo:
    with gr.Sidebar():
        gr.Markdown("## Filters")
        country = gr.Dropdown(country_choices(), value=[], multiselect=True, label="Country (NOC)")
        sport = gr.Dropdown(sport_choices(), value=[], multiselect=True, label="Sport")
        medal = gr.CheckboxGroup(MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type")

    gr.Markdown("# Olympic Forecast Engine")
    with gr.Tab("Overview"):
        overview_outputs = overview.build()
    with gr.Tab("Global & Continental"):
        world_outputs = world.build()
    for name in pending:
        with gr.Tab(name):
            gr.Markdown("Coming soon.")

    filters = [country, sport, medal]
    gr.on(
        [demo.load] + [item.change for item in filters],
        refresh,
        inputs=filters,
        outputs=overview_outputs + world_outputs,
        trigger_mode="always_last",
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
