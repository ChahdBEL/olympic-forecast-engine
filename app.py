import os

import gradio as gr

from src.filters import MEDAL_TYPES, country_choices, filter_data, sport_choices
from src.tabs import athletes, download, forecast, overview, results, schedule, spotlight, timemachine, world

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


def refresh(nocs, sports, medal_types, query, day, first, second, year):
    selection = filter_data(nocs, sports, medal_types)
    return (
        overview.update(selection, sports)
        + world.update(selection, nocs)
        + athletes.update(selection, sports, query)
        + schedule.update(selection, day)
        + forecast.update(nocs, sports)
        + results.update(nocs, sports, medal_types)
        + spotlight.duel(first, second, sports, medal_types)
        + timemachine.update(year, nocs, sports)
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
        download.build([country, sport, medal])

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
    with gr.Tab("Results"):
        result_outputs = results.build()
    with gr.Tab("Spotlight & Duel"):
        duel_inputs, duel_outputs = spotlight.build()
    with gr.Tab("Time Machine"):
        year, time_outputs = timemachine.build()

    filters = [country, sport, medal]
    gr.on(
        [demo.load] + [item.change for item in filters],
        refresh,
        inputs=filters + [query, day] + duel_inputs + [year],
        outputs=(overview_outputs + world_outputs + athlete_outputs + schedule_outputs + forecast_outputs
                 + result_outputs + duel_outputs + time_outputs),
        trigger_mode="always_last",
    )
    query.change(search_athletes, filters + [query], athlete_outputs[0], trigger_mode="always_last")
    day.change(change_day, filters + [day], schedule_outputs[0])
    gr.on([item.change for item in duel_inputs], spotlight.duel, duel_inputs + [sport, medal], duel_outputs,
          trigger_mode="always_last")
    year.change(timemachine.update, [year, country, sport], time_outputs)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), head=HEAD)
