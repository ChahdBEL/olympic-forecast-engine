import numpy as np
import pandas as pd

HOSTS = {
    1984: "USA", 1988: "KOR", 1992: "ESP", 1996: "USA", 2000: "AUS", 2004: "GRE", 2008: "CHN",
    2012: "GBR", 2016: "BRA", 2020: "JPN", 2024: "FRA", 2028: "USA", 2032: "AUS",
}
EDITIONS = sorted(HOSTS)
FIRST_MODEL_YEAR = 1996
KEYS = ["year", "noc", "sport"]
NUMERIC = [
    "medals_prev1", "medals_prev2", "medals_prev3", "medals_mean3", "gold_prev1", "gold_mean3",
    "share_prev1", "share_mean3", "trend", "athletes", "athletes_prev1", "athletes_change",
    "athlete_share", "delegation", "events", "noc_medals_prev1", "noc_sports_prev1", "host", "next_host",
]
FEATURES = NUMERIC + ["sport"]


def lagged(panel, column, lag):
    earlier = panel[KEYS + [column]].copy()
    position = earlier["year"].map(EDITIONS.index) + lag
    earlier = earlier[position < len(EDITIONS)].copy()
    earlier["year"] = [EDITIONS[i] for i in position[position < len(EDITIONS)]]
    merged = panel[KEYS].merge(earlier, on=KEYS, how="left")
    return merged[column].fillna(0).to_numpy()


def add_features(panel):
    table = panel.reset_index(drop=True).copy()
    sport_medals = table.groupby(["year", "sport"])["medals"].transform("sum")
    table["share"] = (table["medals"] / sport_medals.where(sport_medals > 0)).fillna(0)

    for lag in [1, 2, 3]:
        table[f"medals_prev{lag}"] = lagged(table, "medals", lag)
        table[f"gold_prev{lag}"] = lagged(table, "gold", lag)
        table[f"share_prev{lag}"] = lagged(table, "share", lag)
    for name in ["medals", "gold", "share"]:
        table[f"{name}_mean3"] = table[[f"{name}_prev{lag}" for lag in [1, 2, 3]]].mean(axis=1)

    table["trend"] = table["medals_prev1"] - table["medals_prev2"]
    table["athletes_prev1"] = lagged(table, "athletes", 1)
    table["athletes_change"] = table["athletes"] - table["athletes_prev1"]
    table["delegation"] = table.groupby(["year", "noc"])["athletes"].transform("sum")
    sport_athletes = table.groupby(["year", "sport"])["athletes"].transform("sum")
    table["athlete_share"] = (table["athletes"] / sport_athletes.where(sport_athletes > 0)).fillna(0)

    totals = table.groupby(["year", "noc"]).agg(
        medals=("medals", "sum"), sports=("medals", lambda values: (values > 0).sum())
    ).reset_index()
    for name, column in [("noc_medals_prev1", "medals"), ("noc_sports_prev1", "sports")]:
        earlier = totals[["year", "noc", column]].copy()
        following = dict(zip(EDITIONS[:-1], EDITIONS[1:]))
        earlier["year"] = earlier["year"].map(following)
        merged = table[["year", "noc"]].merge(earlier, on=["year", "noc"], how="left")
        table[name] = merged[column].fillna(0).to_numpy()

    following_host = {year: HOSTS[later] for year, later in zip(EDITIONS[:-1], EDITIONS[1:])}
    table["host"] = (table["noc"] == table["year"].map(HOSTS)).astype(int)
    table["next_host"] = (table["noc"] == table["year"].map(following_host)).astype(int)
    return table


def model_table(panel):
    table = add_features(panel)
    table = table[(table["year"] >= FIRST_MODEL_YEAR) & (table["athletes"] > 0)].reset_index(drop=True)
    table["sport"] = pd.Categorical(table["sport"], categories=sorted(panel["sport"].unique()))
    table["won"] = (table["medals"] > 0).astype(int)
    return table


def per_event_ratio(panel, year):
    previous = panel[panel["year"] < year]
    totals = previous.groupby(["sport", "year"]).agg(medals=("medals", "sum"), events=("events", "max"))
    totals = totals[totals["medals"] > 0].sort_index()
    ratio = (totals["medals"] / totals["events"]).groupby(level="sport").last()
    return ratio.replace([np.inf, -np.inf], np.nan).dropna()
