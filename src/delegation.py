import json

import numpy as np
import pandas as pd

from src import models as m
from src import train
from src.data import ROOT, load
from src.features import EDITIONS, FIRST_MODEL_YEAR, add_features, model_table

YEARS = [2012, 2016, 2020]
CHOICES = {"last Games": 1, "average of last 2": 2, "average of last 3": 3, "average since 1996": None}


def estimated_entries(panel, year, window):
    earlier = [y for y in EDITIONS if FIRST_MODEL_YEAR <= y < year]
    if window:
        earlier = earlier[-window:]
    past = panel[panel["year"].isin(earlier)]
    athletes = past.groupby(["noc", "sport"])["athletes"].sum() / len(earlier)
    events = panel[panel["year"] == year].groupby("sport")["events"].max()
    rows = athletes[athletes > 0].rename("athletes").reset_index()
    rows = rows[rows["sport"].isin(events.index)]
    return rows.assign(year=year, events=rows["sport"].map(events), gold=0, silver=0, bronze=0, medals=0)


def country_errors(panel, table, year):
    rows = table[table["year"] < year]
    classifier, _ = m.fit_classifier("lightgbm", train.params_for("lightgbm"), rows)
    calibrator = m.fit_calibrator("lightgbm", train.params_for("lightgbm"), table, year)
    count, _ = m.fit_count(train.params_for("count"), rows)
    actual = panel[panel["year"] == year].groupby("noc")["medals"].sum()
    errors = {}
    for label, window in CHOICES.items():
        future = estimated_entries(panel, year, window)
        combined = add_features(pd.concat([panel[panel["year"] < year], future], ignore_index=True))
        test = combined[combined["year"] == year].reset_index(drop=True)
        test["sport"] = pd.Categorical(test["sport"], categories=table["sport"].cat.categories)
        p = m.calibrated(calibrator, m.probabilities(classifier, test))
        expected = m.scale_to_available(test, p * (1 + m.extra_medals(count, test)), panel, year)
        predicted = pd.Series(np.asarray(expected), index=test["noc"]).groupby(level=0).sum()
        both = pd.concat([actual, predicted], axis=1).fillna(0)
        errors[label] = float((both.iloc[:, 0] - both.iloc[:, 1]).abs().mean())
    return errors


def main():
    panel = load("panel")
    table = model_table(panel)
    report = pd.DataFrame([country_errors(panel, table, year) for year in YEARS], index=YEARS)
    print(report.round(3).to_string())
    print(report.mean().round(3).to_string())
    (ROOT / "models" / "delegation.json").write_text(json.dumps(report.mean().round(4).to_dict(), indent=2))


if __name__ == "__main__":
    main()
