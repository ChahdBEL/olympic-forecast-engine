import json

import pandas as pd

from src import models as m
from src import train
from src.data import PROCESSED, ROOT, load
from src.features import model_table
from src.simulate import apply_factors, simulate, sport_factors

YEARS = [2016, 2020, 2024]


def save_intervals(panel, test, p, extra, year):
    sigma = json.loads((ROOT / "models" / "simulation.json").read_text())["sigma"]
    scaled, scaled_extra = apply_factors(test, p, extra, sport_factors(test, p, extra, panel, year))
    ranges = simulate(test, scaled, scaled_extra, sigma)[["noc", "low", "high"]]
    actual = test.groupby("noc")["medals"].sum().rename("actual").reset_index()
    ranges.merge(actual, on="noc").round(4).to_csv(PROCESSED / "intervals_2024.csv", index=False)


def main():
    panel = load("panel")
    table = model_table(panel)
    frames = []
    for year in YEARS:
        train_rows, test = table[table["year"] < year], table[table["year"] == year]
        p = train.stage1_probabilities("lightgbm", train.params_for("lightgbm"), table, year)[2]
        count, _ = m.fit_count(train.params_for("count"), train_rows)
        extra = m.extra_medals(count, test)
        expected = m.scale_to_available(test, p * (1 + extra), panel, year)
        if year == YEARS[-1]:
            save_intervals(panel, test, p, extra, year)
        frames.append(pd.DataFrame({
            "year": year, "noc": test["noc"], "sport": test["sport"].astype(str),
            "actual": test["medals"], "probability": p.round(4), "expected": expected.round(4),
        }))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(PROCESSED / "backtest.csv", index=False)
    print(result.groupby("year")[["actual", "expected"]].sum().round(1).to_string())


if __name__ == "__main__":
    main()
