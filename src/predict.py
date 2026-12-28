from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.data import ROOT, load
from src.features import add_features

MODEL_FILE = ROOT / "models" / "model.joblib"
YEAR = 2028
BASE_YEAR = 2024
NEW_SPORTS = ["Baseball/Softball", "Cricket", "Flag Football", "Lacrosse", "Squash"]
DROPPED_SPORTS = ["Breaking"]
EXCLUDED_NOCS = ["AIN", "EOR"]
EVENT_CHANGES = {
    "Archery": 1, "Artistic Gymnastics": 1, "Athletics": 1, "Boxing": 1, "Golf": 1,
    "Sport Climbing": 2, "Swimming": 6, "Table Tennis": 1,
}
LABELS = {
    "medals_prev1": "medals at the last Games", "medals_prev2": "medals two Games ago",
    "medals_prev3": "medals three Games ago", "medals_mean3": "average medals over three Games",
    "gold_prev1": "golds at the last Games", "gold_mean3": "average golds over three Games",
    "share_prev1": "share of the sport's medals last time", "share_mean3": "share of the sport's medals over three Games",
    "trend": "trend between the last two Games", "athletes": "athletes entered in this sport",
    "athletes_prev1": "athletes entered last time", "athletes_change": "change in the number of athletes",
    "athlete_share": "share of all athletes in the sport", "delegation": "size of the whole delegation",
    "events": "number of events in the sport", "noc_medals_prev1": "the country's medals in all sports last time",
    "noc_sports_prev1": "number of sports the country won medals in", "host": "hosting the Games",
    "next_host": "hosting the following Games", "sport": "the sport itself",
}
SIMULATIONS = 10000
LIMITS = {
    "athletes": 500, "delegation": 1500, "events": 100, "medals_prev1": 200, "medals_prev2": 200,
    "medals_prev3": 200, "gold_prev1": 200,
}


@lru_cache(maxsize=1)
def bundle():
    return joblib.load(MODEL_FILE)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def future_panel():
    panel = load("panel")
    future = panel[(panel["year"] == BASE_YEAR) & (panel["athletes"] > 0)].copy()
    future = future[~future["sport"].isin(DROPPED_SPORTS) & ~future["noc"].isin(EXCLUDED_NOCS)]
    future["year"] = YEAR
    future["events"] = future["events"] + future["sport"].map(EVENT_CHANGES).fillna(0).astype(int)
    future[["gold", "silver", "bronze", "medals"]] = 0
    return panel, future


@lru_cache(maxsize=1)
def future_table():
    panel, future = future_panel()
    table = add_features(pd.concat([panel, future], ignore_index=True))
    return table[table["year"] == YEAR].reset_index(drop=True)


def sport_events(sport):
    panel = load("panel")
    past = panel[(panel["year"] == BASE_YEAR) & (panel["sport"] == sport)]["events"]
    return int(past.max() + EVENT_CHANGES.get(sport, 0)) if len(past) else 0


@lru_cache(maxsize=512)
def base_row(noc, sport):
    table = future_table()
    found = table[(table["noc"] == noc) & (table["sport"] == sport)]
    if len(found):
        return found.iloc[0]
    panel, future = future_panel()
    extra = pd.DataFrame([{"year": YEAR, "noc": noc, "sport": sport, "athletes": 0, "gold": 0, "silver": 0,
                           "bronze": 0, "medals": 0, "events": sport_events(sport)}])
    table = add_features(pd.concat([panel, future, extra], ignore_index=True))
    return table[(table["year"] == YEAR) & (table["noc"] == noc) & (table["sport"] == sport)].iloc[0]


def features_frame(rows):
    table = pd.DataFrame(rows).copy()
    table["sport"] = pd.Categorical(table["sport"], categories=bundle()["sports"])
    return table[bundle()["features"]].astype({name: float for name in bundle()["features"] if name != "sport"})


def raw_outputs(table):
    model = bundle()
    frame = features_frame(table)
    raw = model["classifier"].predict_proba(frame)[:, 1]
    p = model["calibrator"].predict_proba(logit(raw))[:, 1]
    extra = np.clip(model["count"].predict(frame), 0, None)
    return p, extra


def scale(p, extra, factor):
    target = p * (1 + extra) * factor
    scaled_p = np.clip(p * factor, 0, 0.999)
    scaled_extra = np.clip(target / np.maximum(scaled_p, 1e-9) - 1, 0, None)
    return scaled_p, scaled_extra


def sample_counts(rng, p, extra, cap, size, effect=None):
    p, extra, cap = np.asarray(p), np.asarray(extra), np.asarray(cap)
    shape = (len(p), size)
    probability, mean = np.broadcast_to(p[:, None], shape), np.broadcast_to(extra[:, None], shape)
    if effect is not None:
        probability, mean = np.clip(probability * effect, 0, 0.999), mean * effect
    won = rng.random(shape) < probability
    return np.minimum(won * (1 + rng.poisson(mean)), cap[:, None])


def inputs_for(noc, sport):
    row = base_row(noc, sport)
    return {
        "athletes": int(row["athletes"]), "delegation": int(row["delegation"]), "events": int(row["events"]),
        "medals_prev1": int(row["medals_prev1"]), "medals_prev2": int(row["medals_prev2"]),
        "medals_prev3": int(row["medals_prev3"]), "gold_prev1": int(row["gold_prev1"]), "host": bool(row["host"]),
    }


def sport_total(sport, year, column):
    panel = load("panel")
    return panel[(panel["year"] == year) & (panel["sport"] == sport)][column].sum()


def build_row(noc, sport, values):
    row = base_row(noc, sport).to_dict()
    original = dict(row)
    for name in ["athletes", "delegation", "events", "medals_prev1", "medals_prev2", "medals_prev3", "gold_prev1"]:
        row[name] = max(0, float(values[name]))
    row["delegation"] = max(row["delegation"], row["athletes"])
    row["host"] = int(bool(values["host"]))
    for lag, year in [(1, 2024), (2, 2020), (3, 2016)]:
        total = sport_total(sport, year, "medals")
        row[f"share_prev{lag}"] = min(row[f"medals_prev{lag}"] / total, 1) if total else 0.0
    row["medals_mean3"] = np.mean([row[f"medals_prev{lag}"] for lag in [1, 2, 3]])
    row["share_mean3"] = np.mean([row[f"share_prev{lag}"] for lag in [1, 2, 3]])
    row["gold_mean3"] = original["gold_mean3"] + (row["gold_prev1"] - original["gold_prev1"]) / 3
    row["trend"] = row["medals_prev1"] - row["medals_prev2"]
    row["athletes_change"] = row["athletes"] - row["athletes_prev1"]
    others = sport_total(sport, BASE_YEAR, "athletes") - original["athletes"]
    total = others + row["athletes"]
    row["athlete_share"] = row["athletes"] / total if total > 0 else 0.0
    row["noc_medals_prev1"] = max(0, original["noc_medals_prev1"] + row["medals_prev1"] - original["medals_prev1"])
    return row


def sport_factor(sport, events):
    factors = load("forecast_sports").set_index("sport")
    if sport not in factors.index:
        return 1.0
    return factors.loc[sport, "factor"] * events / factors.loc[sport, "events"]


def explain(row, top=5):
    contributions = bundle()["classifier"].predict(features_frame([row]), pred_contrib=True)[0][:-1]
    order = np.argsort(-np.abs(contributions))[:top]
    reasons = []
    for index in order:
        name = bundle()["features"][index]
        value = row[name]
        if name in ["host", "next_host"]:
            value = "yes" if value else "no"
        elif name != "sport":
            value = f"{value:.1%}" if "share" in name else f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"
        reasons.append((LABELS[name], value, float(contributions[index])))
    return reasons


def predict(noc, sport, values, seed=42):
    noc, sport = str(noc or "").strip().upper(), str(sport or "").strip()
    if not noc or not sport:
        raise ValueError("Choose a country and a sport.")
    if sport not in bundle()["sports"] or sport in DROPPED_SPORTS:
        raise ValueError(f"No forecast for '{sport}': the model has no history for it in the LA 2028 programme.")
    numbers = [values[name] for name in values if name != "host"]
    if any(number is None or not np.isfinite(number) or number < 0 for number in numbers):
        raise ValueError("All numbers must be filled in and cannot be negative.")
    for name, limit in LIMITS.items():
        if values[name] > limit:
            raise ValueError(f"{LABELS.get(name, name).capitalize()}: the largest value accepted is {limit}.")
    if values["events"] < 1:
        raise ValueError("The sport needs at least one event.")
    if values["athletes"] < 1:
        raise ValueError("Enter at least one athlete: with no entry there is no medal to forecast.")
    row = build_row(noc, sport, values)
    p, extra = raw_outputs([row])
    p, extra = scale(p, extra, sport_factor(sport, row["events"]))
    draws = sample_counts(np.random.default_rng(seed), p, extra, [2 * row["events"]], SIMULATIONS)[0]
    warnings = []
    if noc not in set(load("panel")["noc"]):
        warnings.append(f"'{noc}' is not in the data: it is treated as a country with no history.")
    return {
        "probability": float(p[0]), "expected": float(draws.mean()),
        "low": int(np.quantile(draws, 0.1)), "high": int(np.quantile(draws, 0.9)),
        "confidence": float(max(p[0], 1 - p[0])), "reasons": explain(row), "warnings": warnings,
        "features": {name: row[name] for name in bundle()["features"]},
    }
