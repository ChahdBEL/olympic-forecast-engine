import os

import gradio as gr

from src.filters import MEDAL_TYPES, country_choices, filter_data, sport_choices
from src.tabs import athletes, forecast, overview, schedule, world

HEAD = """
<script>
document.addEventListener("click", (event) => {
  const wrap = event.target.closest(".secondary-wrap");
  if (wrap && event.target.tagName !== "INPUT" && !event.target.closest(".remove-all")) {
    wrap.querySelector("input")?.focus();
  }
});
</script>
"""


def refresh(nocs, sports, medal_types, query, day):
    selection = filter_data(nocs, sports, medal_types)
    return (
        overview.update(selection, sports)
        + world.update(selection, nocs)
        + athletes.update(selection, sports, query)
        + schedule.update(selection, day)
        + forecast.update(nocs, sports)
    )


def search_athletes(nocs, sports, medal_types, query):
    return athletes.athlete_list(filter_data(nocs, sports, medal_types).athletes, query)


def change_day(nocs, sports, medal_types, day):
    return schedule.timeline(filter_data(nocs, sports, medal_types).sessions, day)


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
    with gr.Tab("Athletes"):
        query, athlete_outputs = athletes.build()
    with gr.Tab("Schedule & Venues"):
        day, schedule_outputs = schedule.build()
    with gr.Tab("Forecast"):
        forecast_outputs = forecast.build()

    filters = [country, sport, medal]
    gr.on(
        [demo.load] + [item.change for item in filters],
        refresh,
        inputs=filters + [query, day],
        outputs=overview_outputs + world_outputs + athlete_outputs + schedule_outputs + forecast_outputs,
        trigger_mode="always_last",
    )
    query.change(search_athletes, filters + [query], athlete_outputs[0], trigger_mode="always_last")
    day.change(change_day, filters + [day], schedule_outputs[0])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), head=HEAD)
