import json

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from src.data import ROOT, load
from src.monitoring import model_version
from src.tabs.forecast import with_country
from src.tabs.overview import style
from src.theme import STONE, TRACK_MID

GRACENOTE_URL = "https://www.nielsen.com/news-center/2024/virtual-medal-table-forecast/"
METHODS = [("This model", "lightgbm"), ("Same as previous Games", "previous_games"),
           ("Average of last 3 Games", "three_games_average")]
BINS = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]


def metrics():
    return json.loads((ROOT / "models" / "test_2024.json").read_text())


def baselines():
    report = metrics()
    return pd.DataFrame([
        {"Method": label, "PR AUC": round(report[key]["pr_auc"], 3), "Brier": round(report[key]["brier"], 3),
         "MAE": round(report[key]["country_mae"], 2), "Rank": round(report[key]["spearman"], 3)}
        for label, key in METHODS
    ])


def countries_2024():
    table = load("backtest")
    return table[table["year"] == 2024].groupby("noc", as_index=False)[["actual", "expected"]].sum()


def gracenote():
    published = pd.read_csv(ROOT / "data" / "gracenote_2024.csv")
    return published.merge(countries_2024(), on="noc", how="left")


def gracenote_table(table):
    top = with_country(table.head(10))
    return pd.DataFrame({
        "Country": top["Country"], "Actual": top["actual"].astype(int),
        "Gracenote": top["predicted"], "This model": top["expected"].round(0).astype(int),
    })


def gracenote_text(table):
    def error(column, rows):
        return (rows[column] - rows["actual"]).abs().mean()

    top = table.head(10)
    return (f"[Gracenote]({GRACENOTE_URL}) published its forecast before Paris 2024. "
            f"Average error on its top 10 countries: **Gracenote {error('predicted', top):.1f} medals, "
            f"this model {error('expected', top):.1f}**. On its top {len(table)}: "
            f"**{error('predicted', table):.1f} against {error('expected', table):.1f}**. "
            "Our numbers were computed after the Games, from information known before them. "
            "Gracenote also uses World Championship and World Cup results, which this model does not see.")


def calibration():
    table = load("backtest")
    table = table[table["year"] == 2024]
    groups = table.assign(won=table["actual"] > 0, bin=pd.cut(table["probability"], BINS, include_lowest=True))
    return groups.groupby("bin", observed=True).agg(
        predicted=("probability", "mean"), observed=("won", "mean"), rows=("won", "size")).reset_index(drop=True)


def calibration_chart():
    table = calibration()
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                                  line={"dash": "dash", "color": STONE}, hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=table["predicted"], y=table["observed"], mode="lines+markers", name="This model, 2024",
        marker={"size": 10, "color": TRACK_MID}, customdata=table["rows"],
        hovertemplate="Predicted %{x:.0%}<br>Won a medal %{y:.0%}<br>%{customdata} cases<extra></extra>"))
    figure.update_layout(height=380)
    figure.update_xaxes(title="Predicted chance of a medal", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title="Share that won one", tickformat=".0%", range=[0, 1.02])
    return style(figure, "Are the chances honest?")


def coverage_text():
    table = load("intervals_2024")
    inside = table["actual"].between(table["low"], table["high"])
    medal = table["high"] >= 1
    return (f"In 2024 the real total fell inside the 80% range for **{inside.mean():.0%}** of {len(table)} countries, "
            f"and for **{inside[medal].mean():.0%}** of the {medal.sum()} countries whose range reaches at least one medal. "
            "Many small countries have the range 0 - 0 or 0 - 1, which makes the first figure look better.")


def misses():
    table = countries_2024().merge(load("intervals_2024")[["noc", "low", "high"]], on="noc")
    table["difference"] = table["actual"] - table["expected"]
    table = with_country(table.reindex(table["difference"].abs().sort_values(ascending=False).index).head(10))
    return pd.DataFrame({
        "Country": table["Country"], "Actual": table["actual"].astype(int), "Model": table["expected"].round(1),
        "Gap": table["difference"].round(1),
        "80% range": [f"{low:.0f} - {high:.0f}" for low, high in zip(table["low"], table["high"])],
    })


def version_text():
    return f"""- **Model**: LightGBM for the chance of at least one medal, then a count model for how many. Running file: `{model_version()}`.
- **W&B Registry**: model `olympic-medal-forecast` and data `olympic-processed`, alias `production`.
- **Training data**: one row per year, country and sport, 1996 to 2024. Settings were chosen on 2016 and 2020; 2024 was used once, as the test."""


LIMITS = """- A simple 3-Games average ranks countries slightly better (Rank, Spearman) than this model.
- It does not see World Championships, injuries, qualification or rule changes.
- A country that hosted (France in 2024) or changed a lot between Games is harder to predict.
- New LA 2028 sports have no past entries and are not forecast.
- 2024 is a single test. One Games cannot settle which method is best.
- The global filters do not change this tab: it describes the model itself."""


def build():
    gr.Markdown("## Is it better than simple rules?\nTest on Paris 2024, which the model did not learn from.")
    gr.Dataframe(baselines(), interactive=False, wrap=True, elem_classes="fit", label="Comparison on 2024")
    gr.Markdown("PR AUC: how well medal winners are ranked first (higher is better). Brier: error of the chances "
                "(lower is better). MAE: medals off per country (lower is better). Rank: Spearman agreement with the "
                "real country ranking (higher is better).")
    comparison = gracenote()
    gr.Markdown("## Against a professional forecast\n" + gracenote_text(comparison))
    gr.Dataframe(gracenote_table(comparison), interactive=False, elem_classes="fit", label="Gracenote top 10")
    gr.Plot(calibration_chart(), show_label=False)
    gr.Markdown(coverage_text())
    gr.Markdown("## Biggest misses in 2024\nPossible reasons, not proven ones: a home crowd, "
                "a new generation of athletes, or form that only recent competitions would show.")
    gr.Dataframe(misses(), interactive=False, elem_classes="fit", label="Largest errors")
    gr.Markdown("## Limits\n" + LIMITS)
    gr.Markdown("## Version\n" + version_text())
