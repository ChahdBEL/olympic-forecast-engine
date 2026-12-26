from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PARIS = RAW / "paris2024"
HISTORY = RAW / "history"

MEDAL_NAMES = {"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"}
SPORT_MAP = {
    "Equestrian Dressage": "Equestrian",
    "Equestrian Eventing": "Equestrian",
    "Equestrian Jumping": "Equestrian",
    "Trampolining": "Trampoline Gymnastics",
}
NOC_MAP = {"ROC": "RUS", "FRG": "GER"}
VENUE_MAP = {
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "La Concorde 1": "La Concorde",
    "La Concorde 2": "La Concorde",
    "La Concorde 3": "La Concorde",
    "La Concorde 4": "La Concorde",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
    "Le Golf National": "Golf National",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "South Paris Arena 1": "South Paris Arena",
    "South Paris Arena 4": "South Paris Arena",
    "South Paris Arena 6": "South Paris Arena",
}
KEYS = ["year", "noc", "sport"]
FIRST_YEAR = 1984


def parse_list(column):
    return column.fillna("").str.strip("[]").str.replace("['\"]", "", regex=True).map(
        lambda text: [part for part in text.split(", ") if part]
    )


def clean_athletes(raw):
    athletes = raw.rename(columns={"country_code": "noc"}).copy()
    athletes[["height", "weight"]] = athletes[["height", "weight"]].replace(0, np.nan)
    athletes["disciplines"] = parse_list(athletes["disciplines"])
    athletes["birth_date"] = pd.to_datetime(athletes["birth_date"])
    games_start = pd.Timestamp("2024-07-26")
    athletes["age"] = (games_start - athletes["birth_date"]).dt.days // 365.25
    columns = ["code", "name", "gender", "noc", "country", "height", "weight",
               "disciplines", "birth_date", "age", "coach"]
    return athletes[columns]


def clean_medals(raw):
    medals = raw.rename(columns={"country_code": "noc", "discipline": "sport", "code": "winner_code"}).copy()
    medals["medal_type"] = medals["medal_type"].map(MEDAL_NAMES)
    medals["medal_date"] = pd.to_datetime(medals["medal_date"])
    columns = ["medal_type", "medal_date", "noc", "country", "sport", "event", "name", "gender", "winner_code"]
    return medals[columns]


def clean_medallists(raw):
    medallists = raw.rename(
        columns={"country_code": "noc", "discipline": "sport", "code_athlete": "athlete_code"}
    ).copy()
    medallists["medal_type"] = medallists["medal_type"].map(MEDAL_NAMES)
    return medallists[["athlete_code", "noc", "sport", "event", "medal_type"]]


def clean_schedule(raw):
    schedule = raw.copy()
    schedule["start_date"] = pd.to_datetime(schedule["start_date"], utc=True).dt.tz_convert("Europe/Paris")
    schedule["end_date"] = pd.to_datetime(schedule["end_date"], utc=True).dt.tz_convert("Europe/Paris")
    schedule["venue_name"] = schedule["venue"].replace(VENUE_MAP)
    columns = ["start_date", "end_date", "discipline", "event", "event_medal", "phase",
               "gender", "venue", "venue_name"]
    return schedule[columns]


def summer_results(results):
    summer = results[results["edition"].str.contains("Summer Olympics")].drop_duplicates().copy()
    summer["year"] = summer["edition"].str[:4].astype(int)
    summer = summer[summer["year"] >= FIRST_YEAR]
    summer["noc"] = summer["country_noc"].replace(NOC_MAP)
    summer["original_sport"] = summer["sport"]
    summer["sport"] = summer["sport"].replace(SPORT_MAP)
    return summer


def medal_counts(medals):
    counts = medals.groupby(KEYS + ["medal_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["Gold", "Silver", "Bronze"], fill_value=0)
    counts.columns = ["gold", "silver", "bronze"]
    counts["medals"] = counts.sum(axis=1)
    return counts.reset_index()


def assemble_panel(entrants, medals, events):
    panel = entrants.merge(medal_counts(medals), on=KEYS, how="outer")
    panel = panel.merge(events, on=["year", "sport"], how="inner")
    numbers = ["athletes", "gold", "silver", "bronze", "medals"]
    panel[numbers] = panel[numbers].fillna(0).astype(int)
    return panel.sort_values(KEYS).reset_index(drop=True)


def history_panel(results):
    summer = summer_results(results)
    won = summer.dropna(subset=["medal"]).drop_duplicates(
        ["year", "noc", "original_sport", "event", "medal"]
    )
    won = won.rename(columns={"medal": "medal_type"})
    medal_sports = won[["year", "sport"]].drop_duplicates()
    events = summer.merge(medal_sports, on=["year", "sport"])
    events = events.drop_duplicates(["year", "original_sport", "event"])
    events = events.groupby(["year", "sport"]).size().rename("events").reset_index()
    entrants = summer.groupby(KEYS)["athlete_id"].nunique().rename("athletes").reset_index()
    return assemble_panel(entrants, won, events)


def paris_panel(athletes, medals, events):
    entrants = athletes.explode("disciplines").dropna(subset=["disciplines", "noc"])
    entrants = entrants.rename(columns={"disciplines": "sport"})
    entrants = entrants.groupby(["noc", "sport"])["code"].nunique().rename("athletes").reset_index()
    entrants["year"] = 2024
    counts = events.groupby("sport").size().rename("events").reset_index()
    counts["year"] = 2024
    return assemble_panel(entrants, medals.assign(year=2024), counts)


def score(value):
    if pd.isna(value):
        return ""
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def clean_results(results):
    table = pd.DataFrame({
        "date": results["date"].str[:10], "sport": results["discipline_name"].replace(SPORT_MAP),
        "round": results["event_stage"], "stage": results["stage"], "match": results["stage_code"],
        "time": results["date"], "name": results["participant_name"], "noc": results["participant_country_code"],
        "result": results["result"].map(score), "outcome": results["result_WLT"], "rank": results["rank"],
    })
    keys = ["sport", "match", "time"]
    paired = table["outcome"].notna() & (table.groupby(keys)["name"].transform("size") == 2)
    matches = table[paired].sort_values(keys + ["outcome"], ascending=[True, True, True, False])
    first = matches.drop_duplicates(keys, keep="first")
    second = matches.drop_duplicates(keys, keep="last")[keys + ["name", "noc", "result"]]
    second = second.rename(columns={"name": "opponent", "noc": "opponent_noc", "result": "opponent_result"})
    table = pd.concat([first.merge(second, on=keys), table[~paired]], ignore_index=True)
    table = table.sort_values(["sport", "time", "round", "rank", "name"])
    columns = ["date", "sport", "round", "stage", "name", "noc", "result", "opponent", "opponent_noc",
               "opponent_result", "rank"]
    return table[columns]


def build():
    athletes = clean_athletes(pd.read_csv(PARIS / "athletes.csv"))
    medals = clean_medals(pd.read_csv(PARIS / "medals.csv"))
    schedule = clean_schedule(pd.read_csv(PARIS / "schedules.csv"))
    events = pd.read_csv(PARIS / "events.csv")
    medallists = clean_medallists(pd.read_csv(PARIS / "medallists.csv"))
    results = pd.read_csv(HISTORY / "Olympic_Athlete_Event_Results.csv")
    panel = pd.concat(
        [history_panel(results), paris_panel(athletes, medals, events)], ignore_index=True
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    athletes.assign(disciplines=athletes["disciplines"].str.join(";")).to_csv(
        PROCESSED / "athletes.csv", index=False
    )
    medals.to_csv(PROCESSED / "medals.csv", index=False)
    medallists.to_csv(PROCESSED / "medallists.csv", index=False)
    schedule.to_csv(PROCESSED / "schedule.csv", index=False)
    events.to_csv(PROCESSED / "events.csv", index=False)
    pd.read_csv(PARIS / "venues.csv").to_csv(PROCESSED / "venues.csv", index=False)
    panel.to_csv(PROCESSED / "panel.csv", index=False)
    matches = pd.concat([pd.read_csv(path, low_memory=False) for path in sorted((PARIS / "results").glob("*.csv"))])
    clean_results(matches).to_csv(PROCESSED / "results.csv", index=False)
    return panel


@lru_cache(maxsize=None)
def load(name):
    table = pd.read_csv(PROCESSED / f"{name}.csv")
    if name == "athletes":
        table["disciplines"] = table["disciplines"].fillna("").map(
            lambda text: [part for part in text.split(";") if part]
        )
    for column in ["birth_date", "medal_date"]:
        if column in table:
            table[column] = pd.to_datetime(table[column])
    for column in ["start_date", "end_date"]:
        if column in table:
            table[column] = pd.to_datetime(table[column], utc=True).dt.tz_convert("Europe/Paris")
    return table


if __name__ == "__main__":
    built = build()
    print(built.groupby("year")[["athletes", "medals", "gold"]].sum().to_string())
    print("rows:", len(built))
