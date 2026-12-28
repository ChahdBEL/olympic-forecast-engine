import os
from html import escape

import gradio as gr

from src import theme
from src.filters import MEDAL_TYPES, country_choices, filter_data, sport_choices
from src.tabs import about, athletes, download, forecast, overview, results, schedule, spotlight, timemachine, world

LANES = "".join(
    f"<path d='M{x} 160C{x} {160 - (320 - x) * .62:.0f} {x + (320 - x) * .42:.0f} {160 - (320 - x) * .62 - 22:.0f} 320 {x * .46 - 10:.0f}'/>"
    for x in range(20, 300, 40)
)
MASTHEAD = (
    "<header class='masthead'><svg viewBox='0 0 320 160' preserveAspectRatio='xMaxYMax slice' aria-hidden='true'>"
    f"<g fill='none' stroke='#FFFFFF' stroke-width='2' opacity='.55'>{LANES}</g></svg>"
    "<h1>Olympic Forecast Engine</h1>"
    "<p>Explore every medal from Paris 2024, then see who is likely to win in Los Angeles 2028.</p></header>"
)


def filter_summary(nocs, sports, medal_types):
    names = {value: label for label, value in (c if isinstance(c, tuple) else (c, c) for c in country_choices())}
    chips = [names.get(noc, noc) for noc in nocs or []] + list(sports or [])
    if set(medal_types or []) != set(MEDAL_TYPES):
        chips += list(medal_types or []) or ["No medal type"]
    text = "".join(f"<span class='chip'>{escape(str(chip))}</span>" for chip in chips)
    html = f"<p class='chips'>Filtered by {text}</p>" if chips else "<p class='chips'>Showing all countries, sports and medals.</p>"
    return html, gr.update(visible=bool(chips))


def refresh(nocs, sports, medal_types, query, day, first, second, year):
    selection = filter_data(nocs, sports, medal_types)
    return (
        overview.update(selection, sports)
        + world.update(selection, nocs)
        + athletes.update(selection, sports, query)
        + schedule.update(selection, day)
        + forecast.update(nocs, sports)
        + [forecast.headline(nocs, sports)]
        + results.update(nocs, sports, medal_types)
        + spotlight.duel(first, second, sports, medal_types)
        + timemachine.update(year, nocs, sports)
    )


def search_athletes(nocs, sports, medal_types, query):
    return athletes.athlete_list(filter_data(nocs, sports, medal_types).athletes, query)


def change_day(nocs, sports, medal_types, day):
    return schedule.timeline(filter_data(nocs, sports, medal_types).sessions, day)


with gr.Blocks(title="Olympic Forecast Engine", delete_cache=(3600, 3600)) as demo:
    with gr.Sidebar(width=264):
        gr.Markdown("### Filters")
        country = gr.Dropdown(country_choices(), value=[], multiselect=True, label="Country (NOC)")
        sport = gr.Dropdown(sport_choices(), value=[], multiselect=True, label="Sport")
        medal = gr.CheckboxGroup(MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type")
        download.build([country, sport, medal])

    gr.HTML(MASTHEAD, padding=False)
    with gr.Row(equal_height=True, elem_classes="filterbar"):
        active = gr.HTML()
        reset = gr.Button("Reset filters", visible=False, scale=0, min_width=140)
    with gr.Tabs() as tabs:
        with gr.Tab("Overview"):
            gr.Markdown("## Paris 2024 at a glance\nWho took part and who won the medals?")
            to_forecast = gr.Button("See the LA 2028 forecast", variant="primary", elem_classes="to-forecast")
            overview_outputs = overview.build()
        with gr.Tab("Forecast", id="forecast"):
            gr.Markdown("## LA 2028 medal forecast\nWho is likely to win the most medals next?")
            forecast_outputs = forecast.build()
        with gr.Tab("Global & Continental"):
            gr.Markdown("## Medals around the world\nWhere did the medals go, by continent and country?")
            world_outputs = world.build()
        with gr.Tab("Athletes"):
            gr.Markdown("## Athletes\nWho competed, and how old were they?")
            query, athlete_outputs = athletes.build()
        with gr.Tab("Schedule & Venues"):
            gr.Markdown("## Schedule and venues\nWhen and where did each sport take place?")
            day, schedule_outputs = schedule.build()
        with gr.Tab("Results"):
            gr.Markdown("## Results\nWho faced whom, and what was the score?")
            result_outputs = results.build()
        with gr.Tab("Spotlight & Duel"):
            gr.Markdown("## Algeria and head-to-head\nHow did Algeria do, and how do two countries compare?")
            duel_inputs, duel_outputs = spotlight.build()
        with gr.Tab("Time Machine"):
            gr.Markdown("## Time Machine\nHow close would the model have been at past Games?")
            year, time_outputs = timemachine.build()
        with gr.Tab("About the model"):
            gr.Markdown("## About the model\nHow good is the forecast, and where does it fail?")
            about.build()
    to_forecast.click(lambda: gr.Tabs(selected="forecast"), None, tabs)

    filters = [country, sport, medal]
    reset.click(lambda: ([], [], MEDAL_TYPES), None, filters)
    gr.on([demo.load] + [item.change for item in filters], filter_summary, filters, [active, reset])
    gr.on(
        [demo.load] + [item.change for item in filters],
        refresh,
        inputs=filters + [query, day] + duel_inputs + [year],
        outputs=(overview_outputs + world_outputs + athlete_outputs + schedule_outputs + forecast_outputs
                 + result_outputs + duel_outputs + time_outputs),
        trigger_mode="always_last",
        show_progress="minimal",
    )
    query.change(search_athletes, filters + [query], athlete_outputs[0], trigger_mode="always_last")
    day.change(change_day, filters + [day], schedule_outputs[0])
    gr.on([item.change for item in duel_inputs], spotlight.duel, duel_inputs + [sport, medal], duel_outputs,
          trigger_mode="always_last")
    year.change(timemachine.update, [year, country, sport], time_outputs)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), theme=theme.Track(),
        css=theme.css(), head=theme.HEAD, favicon_path=str(theme.ASSETS / "favicon.svg"), footer_links=[],
        run_history=False,
    )
