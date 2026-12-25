from html import escape

import gradio as gr
import pandas as pd
import plotly.express as px

from src.data import load
from src.photos import find_photo
from src.tabs.overview import empty_figure, style

GENDER_COLORS = {"Female": "#E4572E", "Male": "#4C78A8"}
LIMIT = 50


def display_name(name):
    words = name.split()
    surname = [word for word in words if word.isupper()]
    given = [word for word in words if not word.isupper()]
    return " ".join(given + [word.title() for word in surname])


def matches(athletes, query):
    found = athletes
    for word in (query or "").split():
        found = found[found["name"].str.contains(word, case=False, regex=False)]
    return found.sort_values("name").head(LIMIT)


def choices(athletes, query):
    return [(f"{row.name_} ({row.noc})", int(row.code))
            for row in matches(athletes, query).rename(columns={"name": "name_"}).itertuples()]


def athlete_list(athletes, query):
    options = choices(athletes, query)
    label = f"Athlete ({len(options)} shown, type a name to narrow down)"
    return gr.update(choices=options, value=options[0][1] if options and query else None, label=label)


def measure(value, unit):
    return "Not available" if pd.isna(value) or value == 0 else f"{value:.0f} {unit}"


def avatar(name):
    initials = "".join(word[0] for word in name.split()[:2]).upper()
    return ("<div style='width:140px;height:140px;border-radius:50%;background:#4C78A8;color:white;"
            f"display:flex;align-items:center;justify-content:center;font-size:2.5rem'>{escape(initials)}</div>")


def card(code):
    athletes = load("athletes")
    found = athletes[athletes["code"] == code]
    if found.empty:
        return "<p>Search and select an athlete to see the profile.</p>"
    athlete = found.iloc[0]
    name = display_name(athlete["name"])
    photo = None
    if pd.notna(athlete["birth_date"]) and athlete["disciplines"]:
        photo = find_photo(name, athlete["birth_date"], athlete["disciplines"])
    picture = avatar(name)
    if photo:
        picture = (f"<img src='{escape(photo[0])}' alt='{escape(name)}' style='width:140px;border-radius:10px'>"
                   f"<div style='font-size:.75rem'><a href='{escape(photo[1])}' target='_blank'>Photo: Wikipedia</a></div>")
    coach = athlete["coach"]
    coach = "Not available" if pd.isna(coach) else coach.replace("<br>", ", ")
    rows = {
        "Country": f"{athlete['country']} ({athlete['noc']})",
        "Sports": ", ".join(athlete["disciplines"]) or "Not available",
        "Gender": athlete["gender"],
        "Age at the Games": measure(athlete["age"], "years"),
        "Height": measure(athlete["height"], "cm"),
        "Weight": measure(athlete["weight"], "kg"),
        "Coach": coach,
    }
    details = "".join(
        f"<div><span style='opacity:.7'>{label}:</span> {escape(str(value))}</div>" for label, value in rows.items()
    )
    return ("<div style='display:flex;gap:24px;flex-wrap:wrap;padding:16px;border-radius:10px;"
            f"border:1px solid var(--border-color-primary)'><div>{picture}</div>"
            f"<div><h3 style='margin-top:0'>{escape(name)}</h3>{details}</div></div>")


def age_violin(athletes):
    title = "Age by gender"
    if athletes.empty:
        return empty_figure(title, "No athletes for this selection")
    figure = px.violin(athletes, x="gender", y="age", color="gender", box=True, points=False,
                       color_discrete_map=GENDER_COLORS, labels={"age": "Age", "gender": ""})
    return style(figure, title)


def gender_pie(athletes):
    title = "Gender distribution"
    if athletes.empty:
        return empty_figure(title, "No athletes for this selection")
    counts = athletes["gender"].value_counts().reset_index()
    figure = px.pie(counts, names="gender", values="count", hole=0.55, color="gender",
                    color_discrete_map=GENDER_COLORS)
    figure.update_traces(textinfo="value+percent")
    return style(figure, title)


def age_box(athletes, sports):
    title = "Age by sport" if sports else "Age by sport (10 largest)"
    exploded = athletes[["age", "disciplines"]].explode("disciplines").dropna()
    if sports:
        exploded = exploded[exploded["disciplines"].isin(sports)]
    if exploded.empty:
        return empty_figure(title, "No athletes for this selection")
    order = exploded["disciplines"].value_counts().head(10).index.tolist()
    figure = px.box(exploded[exploded["disciplines"].isin(order)], x="disciplines", y="age", points=False,
                    category_orders={"disciplines": order}, labels={"disciplines": "", "age": "Age"})
    return style(figure, title)


def build():
    with gr.Row():
        query = gr.Textbox(label="Search by name", placeholder="e.g. Sedjati")
        athlete = gr.Dropdown([], value=None, label="Athlete", allow_custom_value=True)
    profile = gr.HTML(card(None))
    with gr.Row():
        violin = gr.Plot(show_label=False)
        gender = gr.Plot(show_label=False)
    boxes = gr.Plot(show_label=False)
    gr.Markdown(
        "Height, weight and coach are often missing in the source data. A photo is shown only when a "
        "Wikipedia page matches the athlete's name, birth date and sport."
    )
    athlete.change(card, athlete, profile)
    return query, [athlete, violin, gender, boxes]


def update(selection, sports, query):
    athletes = selection.athletes
    return [athlete_list(athletes, query), age_violin(athletes), gender_pie(athletes), age_box(athletes, sports)]
