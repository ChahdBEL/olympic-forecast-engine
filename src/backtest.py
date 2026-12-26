import pandas as pd

from src import models as m
from src import train
from src.data import PROCESSED, load
from src.features import model_table

YEARS = [2016, 2020, 2024]


def main():
    panel = load("panel")
    table = model_table(panel)
    frames = []
    for year in YEARS:
        train_rows, test = table[table["year"] < year], table[table["year"] == year]
        p = train.stage1_probabilities("lightgbm", train.params_for("lightgbm"), table, year)[2]
        count, _ = m.fit_count(train.params_for("count"), train_rows)
        expected = m.scale_to_available(test, p * (1 + m.extra_medals(count, test)), panel, year)
        frames.append(pd.DataFrame({
            "year": year, "noc": test["noc"], "sport": test["sport"].astype(str),
            "actual": test["medals"], "expected": expected.round(4),
        }))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(PROCESSED / "backtest.csv", index=False)
    print(result.groupby("year")[["actual", "expected"]].sum().round(1).to_string())


if __name__ == "__main__":
    main()
