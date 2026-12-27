import time
from html import escape

import gradio as gr
import pandas as pd
import plotly.express as px

from src.data import ROOT, load
from src.filters import country_choices
from src.monitoring import log_feedback, log_prediction
from src.predict import DROPPED_SPORTS, NEW_SPORTS, bundle, inputs_for, predict
from src.theme import STONE
from src.tabs.overview import empty_figure, style

FIELDS = [
    ("athletes", "Athletes entered in this sport"), ("delegation", "Total delegation (all sports)"),
    ("events", "Events in this sport"), ("medals_prev1", "Medals in this sport, 2024"),
    ("medals_prev2", "Medals in this sport, 2020"), ("medals_prev3", "Medals in this sport, 2016"),
    ("gold_prev1", "Golds in this sport, 2024"),
]
NAMES = [name for name, _ in FIELDS] + ["host"]
ASSUMPTIONS = (
    "**Assumptions.** Each country sends the same athletes as in 2024 (you can change this below). "
    "Event numbers are 2024 plus the official LA 2028 additions in athletics, swimming, boxing, archery, golf, "
    "artistic gymnastics, table tennis and sport climbing; other changes are not included. "
    f"Not forecast, because there is no 2024 entry to start from: {', '.join(NEW_SPORTS)}. "
    "AIN and the Refugee Team are left out. France's 2024 delegation was a host delegation, so its forecast may "
    "be too high. The medal type filter does not apply to this tab."
)


def with_country(table):
    names = pd.read_csv(ROOT / "data" / "noc_countries.csv").set_index("noc")["country"]
    return table.assign(Country=table["noc"].map(names).fillna(table["noc"]))


def medal_table(nocs, sports):
    if sports:
        table = load("forecast_rows")
        table = table[table["sport"].isin(sports)]
    else:
        table = load("forecast_countries")
    if nocs:
        table = table[table["noc"].isin(nocs)]
    return with_country(table.sort_values("expected", ascending=False))


def chart(table, sports):
    title = "LA 2028: expected medals"
    if table.empty:
        return empty_figure(title, "No forecast for this selection")
    top = table.head(15).copy()
    if sports:
        top["label"] = top["noc"] + " - " + top["sport"]
        figure = px.bar(top, x="expected", y="label", orientation="h", labels={"expected": "Medals", "label": ""})
    else:
        top["plus"] = (top["high"] - top["expected"]).clip(lower=0)
        top["minus"] = (top["expected"] - top["low"]).clip(lower=0)
        figure = px.bar(top, x="expected", y="noc", orientation="h", error_x="plus", error_x_minus="minus",
                        hover_data={"Country": True, "plus": False, "minus": False},
                        labels={"expected": "Medals (line: 80% range)", "noc": ""})
        figure.update_traces(error_x_color=STONE)
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(height=520)
    return style(figure, title)


def display(table, sports):
    if sports:
        return pd.DataFrame({
            "Country": table["Country"], "Sport": table["sport"], "Athletes (2024)": table["athletes"],
            "Medals 2024": table["medals_2024"], "Chance of a medal": (table["probability"] * 100).round().astype(int).astype(str) + "%",
            "Expected 2028": table["expected"].round(2),
        }).head(100)
    return pd.DataFrame({
        "Country": table["Country"], "Medals 2024": table["medals_2024"], "Expected 2028": table["expected"].round(1),
        "80% range": [f"{low:.0f} - {high:.0f}" for low, high in zip(table["low"], table["high"])],
        "Chance of top 10": (table["p_top10"] * 100).round().astype(int).astype(str) + "%",
    }).head(100)


def update(nocs, sports):
    table = medal_table(nocs, sports)
    return [chart(table, sports), display(table, sports)]


def prefill(noc, sport):
    if not noc or not sport:
        return [gr.update() for _ in NAMES]
    values = inputs_for(str(noc).strip().upper(), str(sport).strip())
    return [values[name] for name in NAMES]


def result_html(noc, sport, result):
    reasons = "".join(
        f"<li>{escape(label)}: <b>{escape(str(value))}</b> {'raises' if effect > 0 else 'lowers'} the chance</li>"
        for label, value, effect in result["reasons"]
    )
    warnings = "".join(f"<p><b>Warning:</b> {escape(text)}</p>" for text in result["warnings"])
    return (
        "<div class='sheet'>"
        f"<h3>{escape(noc)} in {escape(sport)}, LA 2028</h3>"
        f"<p class='lead'>{result['probability']:.0%} chance of at least one medal</p>"
        f"<p>Expected medals: <b>{result['expected']:.2f}</b> (80% range {result['low']} to {result['high']})<br>"
        f"Confidence in the yes/no answer: <b>{result['confidence']:.0%}</b></p>{warnings}"
        f"<p>Main factors (SHAP):</p><ul>{reasons}</ul>"
        "<p class='note'>These describe how the model behaves. They do not prove cause and effect.</p></div>"
    )


def run_prediction(noc, sport, *numbers):
    values = dict(zip(NAMES, numbers))
    start = time.perf_counter()
    try:
        result, message = predict(noc, sport, values), None
    except ValueError as error:
        result, message = None, f"<p><b>{escape(str(error))}</b></p>"
    record = log_prediction(noc, sport, values, result, (time.perf_counter() - start) * 1000)
    if result is None:
        return message, None, gr.update(visible=False), ""
    return result_html(str(noc).upper(), str(sport), result), record, gr.update(visible=True), ""


def rate(record, vote):
    if record is None:
        return None, gr.update(visible=False), ""
    sent = log_feedback(record, vote)
    note = "Thanks, your feedback was recorded." if sent else "Thanks. Feedback logging is not available right now."
    return None, gr.update(visible=False), note


def build():
    plot = gr.Plot(show_label=False)
    table = gr.Dataframe(interactive=False, label="Forecast table")
    with gr.Accordion("How this forecast is built and what it assumes", open=False):
        gr.Markdown(ASSUMPTIONS)
    gr.Markdown("## Try your own scenario\nPick a country and a sport, change any number, then predict.")
    sports = [sport for sport in bundle()["sports"] if sport not in DROPPED_SPORTS]
    with gr.Row():
        noc = gr.Dropdown(country_choices(), value="ALG", label="Country (or type a NOC code)", allow_custom_value=True)
        sport = gr.Dropdown(sports, value="Athletics", label="Sport", allow_custom_value=True)
    start = inputs_for("ALG", "Athletics")
    fields = []
    with gr.Row():
        for name, label in FIELDS[:4]:
            fields.append(gr.Number(value=start[name], label=label, precision=0, minimum=0))
    with gr.Row():
        for name, label in FIELDS[4:]:
            fields.append(gr.Number(value=start[name], label=label, precision=0, minimum=0))
        fields.append(gr.Checkbox(value=start["host"], label="Country hosts the Games"))
    button = gr.Button("Predict", variant="primary")
    output = gr.HTML()
    last = gr.State(None)
    with gr.Row(visible=False) as votes:
        up = gr.Button("Useful", icon=str(ROOT / "assets" / "icons" / "up.svg"))
        down = gr.Button("Not useful", icon=str(ROOT / "assets" / "icons" / "down.svg"))
    note = gr.Markdown()
    gr.Markdown("Predictions and ratings are logged to Weights & Biases to monitor the model.")
    gr.on([noc.change, sport.change], prefill, [noc, sport], fields, trigger_mode="always_last")
    button.click(run_prediction, [noc, sport] + fields, [output, last, votes, note])
    up.click(lambda record: rate(record, "up"), last, [last, votes, note])
    down.click(lambda record: rate(record, "down"), last, [last, votes, note])
    return [plot, table]
