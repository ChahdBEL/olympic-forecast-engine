from typing import NamedTuple

import pandas as pd

from src.data import ROOT, load

MEDAL_TYPES = ["Gold", "Silver", "Bronze"]


class Selection(NamedTuple):
    medals: pd.DataFrame
    athletes: pd.DataFrame
    events: pd.DataFrame
    sessions: pd.DataFrame


def country_choices():
    countries = pd.read_csv(ROOT / "data" / "noc_countries.csv")
    present = countries[countries["noc"].isin(load("athletes")["noc"])]
    return sorted((f"{row.country} ({row.noc})", row.noc) for row in present.itertuples())


def sport_choices():
    return sorted(load("events")["sport"].unique())


def by_country_and_sport(table, nocs, sports):
    if nocs:
        table = table[table["noc"].isin(nocs)]
    if sports:
        table = table[table["sport"].isin(sports)]
    return table


def filter_sessions(nocs, sports, medal_types):
    sessions = load("schedule")
    if nocs:
        athletes = load("athletes")
        entered = athletes[athletes["noc"].isin(nocs)]["disciplines"].explode().dropna()
        sessions = sessions[sessions["discipline"].isin(entered)]
    if sports:
        sessions = sessions[sessions["discipline"].isin(sports)]
    if set(medal_types) != set(MEDAL_TYPES):
        codes = set()
        if set(medal_types) & {"Gold", "Silver"}:
            codes.add(1)
        if "Bronze" in medal_types:
            codes.update({1, 3})
        sessions = sessions[sessions["event_medal"].isin(codes)]
    return sessions


def filter_data(nocs=None, sports=None, medal_types=None):
    medal_types = MEDAL_TYPES if medal_types is None else medal_types
    all_types = set(medal_types) == set(MEDAL_TYPES)

    medals = by_country_and_sport(load("medals"), nocs, sports)
    medals = medals[medals["medal_type"].isin(medal_types)]

    athletes = load("athletes")
    if nocs:
        athletes = athletes[athletes["noc"].isin(nocs)]
    if sports:
        wanted = set(sports)
        athletes = athletes[athletes["disciplines"].map(lambda names: bool(wanted & set(names)))]
    if not all_types:
        winners = by_country_and_sport(load("medallists"), nocs, sports)
        winners = winners[winners["medal_type"].isin(medal_types)]
        athletes = athletes[athletes["code"].isin(winners["athlete_code"])]

    events = load("events")
    if sports:
        events = events[events["sport"].isin(sports)]
    if nocs or not all_types:
        won = pd.MultiIndex.from_frame(medals[["sport", "event"]])
        events = events[pd.MultiIndex.from_frame(events[["sport", "event"]]).isin(won)]

    return Selection(medals, athletes, events, filter_sessions(nocs, sports, medal_types))
