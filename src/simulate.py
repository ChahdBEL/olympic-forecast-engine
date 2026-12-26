import json

import numpy as np
import pandas as pd

from src import models as m
from src import train
from src.artifacts import PROJECT
from src.data import PROCESSED, ROOT, load
from src.features import model_table, per_event_ratio
from src.predict import BASE_YEAR, SIMULATIONS, YEAR, future_table, raw_outputs, sample_counts, scale

SIGMAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
TARGET = 0.8
SEED = 42


def sport_factors(table, p, extra, panel, year):
    ratio = table["sport"].astype(str).map(per_event_ratio(panel, year)).fillna(3.0)
    frame = pd.DataFrame({"sport": table["sport"].astype(str).to_numpy(), "events": table["events"].to_numpy(),
                          "available": (ratio * table["events"]).to_numpy(), "expected": p * (1 + extra)})
    sports = frame.groupby("sport").agg(events=("events", "max"), available=("available", "max"),
                                        expected=("expected", "sum"))
    sports["factor"] = sports["available"] / sports["expected"]
    return sports.reset_index()


def apply_factors(table, p, extra, sports):
    factor = table["sport"].astype(str).map(sports.set_index("sport")["factor"]).to_numpy()
    return scale(p, extra, factor)


def simulate(table, p, extra, sigma, size=SIMULATIONS):
    rng = np.random.default_rng(SEED)
    nocs = table["noc"].to_numpy()
    cap = (2 * table["events"]).to_numpy()
    names = np.unique(nocs)
    totals = np.zeros((len(names), size))
    for index, noc in enumerate(names):
        chosen = np.flatnonzero(nocs == noc)
        effect = np.exp(sigma * rng.standard_normal(size) - sigma ** 2 / 2)
        totals[index] = sample_counts(rng, p[chosen], extra[chosen], cap[chosen], size, effect).sum(axis=0)
    ranking = totals + rng.random(totals.shape) * 0.5
    position = (-ranking).argsort(axis=0).argsort(axis=0)
    return pd.DataFrame({
        "noc": names, "expected": totals.mean(axis=1), "low": np.quantile(totals, 0.1, axis=1),
        "high": np.quantile(totals, 0.9, axis=1), "p_top10": (position < 10).mean(axis=1),
    })


def validation_outputs():
    panel = load("panel")
    table = model_table(panel)
    for year in m.VALIDATION_YEARS:
        train_rows, test = table[table["year"] < year], table[table["year"] == year]
        p = train.stage1_probabilities("lightgbm", train.params_for("lightgbm"), table, year)[2]
        count, _ = m.fit_count(train.params_for("count"), train_rows)
        extra = m.extra_medals(count, test)
        p, extra = apply_factors(test, p, extra, sport_factors(test, p, extra, panel, year))
        yield year, test, p, extra


def calibrate_sigma():
    outputs = list(validation_outputs())
    rows = []
    for sigma in SIGMAS:
        for year, test, p, extra in outputs:
            result = simulate(test, p, extra, sigma).set_index("noc")
            actual = test.groupby("noc")["medals"].sum().reindex(result.index)
            inside = (actual >= result["low"]) & (actual <= result["high"])
            large = result["expected"] >= 1
            rows.append({"sigma": sigma, "year": year, "coverage": inside.mean(),
                         "coverage_medal_countries": inside[large].mean()})
    report = pd.DataFrame(rows).groupby("sigma")[["coverage", "coverage_medal_countries"]].mean()
    best = float((report["coverage_medal_countries"] - TARGET).abs().idxmin())
    return best, report


def main():
    sigma, report = calibrate_sigma()
    print(report.round(3).to_string())
    print(f"Chosen country effect: {sigma}")

    panel = load("panel")
    table = future_table()
    p, extra = raw_outputs(table)
    sports = sport_factors(table, p, extra, panel, YEAR)
    p, extra = apply_factors(table, p, extra, sports)

    countries = simulate(table, p, extra, sigma)
    before = panel[panel["year"] == BASE_YEAR].groupby("noc")["medals"].sum()
    countries["medals_2024"] = countries["noc"].map(before).fillna(0).astype(int)
    countries = countries.sort_values("expected", ascending=False)

    rows = table[["noc", "sport", "athletes", "events", "medals_prev1"]].rename(columns={"medals_prev1": "medals_2024"})
    rows = rows.assign(probability=p, expected=p * (1 + extra))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    countries.round(4).to_csv(PROCESSED / "forecast_countries.csv", index=False)
    rows.round(4).to_csv(PROCESSED / "forecast_rows.csv", index=False)
    sports[["sport", "events", "factor"]].round(6).to_csv(PROCESSED / "forecast_sports.csv", index=False)
    summary = {"sigma": sigma, "simulations": SIMULATIONS, "coverage": report.loc[sigma].to_dict()}
    (ROOT / "models" / "simulation.json").write_text(json.dumps(summary, indent=2))
    print(countries.head(15).round(2).to_string(index=False))

    try:
        import wandb

        with wandb.init(project=PROJECT, job_type="simulation", config={"sigma": sigma}) as run:
            run.summary.update(summary["coverage"])
            run.log({"coverage_by_sigma": wandb.Table(dataframe=report.reset_index()),
                     "forecast_2028": wandb.Table(dataframe=countries.reset_index(drop=True))})
    except Exception as error:
        print(f"W&B logging skipped: {error}")


if __name__ == "__main__":
    main()
