import argparse
import json

import joblib
import numpy as np
import pandas as pd
import wandb

from src import models as m
from src.artifacts import PROJECT
from src.data import ROOT, load
from src.features import FEATURES, model_table

MODELS = ROOT / "models"
PARAMS = MODELS / "params.json"
TEST_REPORT = MODELS / "test_2024.json"
MODEL_FILE = MODELS / "model.joblib"
TEST_YEAR = 2024
FORECAST_YEAR = 2028
STAGE1 = ["logistic_regression", "lightgbm", "catboost", "random_forest"]
MODEL_REGISTRY = "wandb-registry-model/olympic-medal-forecast"
DATA_REGISTRY = "wandb-registry-dataset/olympic-processed"

SWEEPS = {
    "stage1": {
        "method": "bayes",
        "metric": {"name": "val_log_loss", "goal": "minimize"},
        "parameters": {
            "n_estimators": {"values": [150, 300, 500, 800]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.005, "max": 0.08},
            "num_leaves": {"values": [7, 15, 31, 63]},
            "min_child_samples": {"values": [20, 40, 60, 100, 200]},
            "subsample": {"distribution": "uniform", "min": 0.6, "max": 1.0},
            "colsample_bytree": {"distribution": "uniform", "min": 0.5, "max": 1.0},
            "reg_lambda": {"distribution": "log_uniform_values", "min": 0.01, "max": 20.0},
        },
    },
    "stage2": {
        "method": "bayes",
        "metric": {"name": "val_country_mae", "goal": "minimize"},
        "parameters": {
            "objective": {"values": ["poisson", "tweedie"]},
            "n_estimators": {"values": [100, 200, 400, 700]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.005, "max": 0.08},
            "num_leaves": {"values": [3, 7, 15, 31]},
            "min_child_samples": {"values": [10, 20, 40, 80]},
            "reg_lambda": {"distribution": "log_uniform_values", "min": 0.01, "max": 20.0},
        },
    },
}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, content):
    MODELS.mkdir(exist_ok=True)
    path.write_text(json.dumps(content, indent=2))


def params_for(name):
    saved = read_json(PARAMS)
    return saved.get(name, m.DEFAULTS[name])


def stage1_probabilities(kind, params, table, year):
    train, test = table[table["year"] < year], table[table["year"] == year]
    model, curves = m.fit_classifier(kind, params, train, test)
    calibrator = m.fit_calibrator(kind, params, table, year)
    return model, calibrator, m.calibrated(calibrator, m.probabilities(model, test)), curves


def evaluate(test, p, expected, panel, year):
    scaled = m.scale_to_available(test, expected, panel, year)
    metrics = m.probability_metrics(test["won"], p)
    metrics.update(m.country_metrics(test, scaled))
    metrics.update({f"unscaled_{key}": value for key, value in m.country_metrics(test, expected).items()})
    return metrics


def log_curves(run, curves):
    if not curves:
        return
    run.define_metric("iteration")
    run.define_metric("loss/*", step_metric="iteration")
    length = max(len(values) for values in curves.values())
    for i in range(0, length, 5):
        row = {name: values[i] for name, values in curves.items() if i < len(values)}
        run.log({"iteration": i + 1, **row})


def average(results):
    return {f"val_{key}": value for key, value in pd.DataFrame(results).mean().items()}


def validate_stage1(kind, params, table, panel):
    results, curves, probabilities = [], {}, {}
    for year in m.VALIDATION_YEARS:
        train, test = table[table["year"] < year], table[table["year"] == year]
        _, _, p, fold_curves = stage1_probabilities(kind, params, table, year)
        count, _ = m.fit_count(params_for("count"), train)
        expected = p * (1 + m.extra_medals(count, test))
        results.append(evaluate(test, p, expected, panel, year))
        curves.update({f"loss/{year}/{name}": values for name, values in fold_curves.items()})
        probabilities[year] = p
    return results, curves, probabilities


def validate_stage2(params, table, panel, probabilities):
    results, curves = [], {}
    for year in m.VALIDATION_YEARS:
        train, test = table[table["year"] < year], table[table["year"] == year]
        count, fold_curves = m.fit_count(params, train, test)
        extra = m.extra_medals(count, test)
        metrics = evaluate(test, probabilities[year], probabilities[year] * (1 + extra), panel, year)
        won = (test["won"] == 1).to_numpy()
        metrics["count_mae"] = float(np.abs(1 + extra[won] - test["medals"].to_numpy()[won]).mean())
        results.append(metrics)
        curves.update({f"loss/{year}/{name}": values for name, values in fold_curves.items()})
    return results, curves


def compare():
    panel = load("panel")
    table = model_table(panel)
    summary = {}
    for name in m.BASELINES:
        with wandb.init(project=PROJECT, job_type="baseline", name=f"baseline-{name}") as run:
            results = []
            for year in m.VALIDATION_YEARS:
                train, test = table[table["year"] < year], table[table["year"] == year]
                p, expected = m.baseline(name, train, test)
                results.append(evaluate(test, p, expected, panel, year))
            summary[name] = average(results)
            run.summary.update(summary[name])
    for kind in STAGE1:
        params = m.DEFAULTS[kind]
        with wandb.init(project=PROJECT, job_type="compare", name=f"stage1-{kind}", config=params) as run:
            results, curves, _ = validate_stage1(kind, params, table, panel)
            log_curves(run, curves)
            summary[kind] = average(results)
            run.summary.update(summary[kind])
    report = pd.DataFrame(summary).T[["val_pr_auc", "val_brier", "val_log_loss", "val_country_mae",
                                      "val_country_rmse", "val_spearman"]]
    with wandb.init(project=PROJECT, job_type="compare", name="comparison-table") as run:
        run.log({"comparison": wandb.Table(dataframe=report.rename_axis("model").reset_index())})
    print(report.round(4).to_string())


def sweep(stage, count):
    panel = load("panel")
    table = model_table(panel)
    probabilities = None
    if stage == "stage2":
        probabilities = validate_stage1("lightgbm", params_for("lightgbm"), table, panel)[2]
    name = "lightgbm" if stage == "stage1" else "count"
    metric = SWEEPS[stage]["metric"]["name"]
    default = m.DEFAULTS[name]
    if stage == "stage1":
        start = average(validate_stage1("lightgbm", default, table, panel)[0])[metric]
    else:
        start = average(validate_stage2(default, table, panel, probabilities)[0])[metric]
    best = {"score": start, "params": default}

    def trial():
        with wandb.init(job_type=f"sweep-{stage}") as run:
            params = dict(run.config)
            if stage == "stage1":
                results, curves, _ = validate_stage1("lightgbm", params, table, panel)
            else:
                results, curves = validate_stage2(params, table, panel, probabilities)
            log_curves(run, curves)
            scores = average(results)
            run.summary.update(scores)
            if scores[metric] < best["score"]:
                best.update(score=scores[metric], params=params)

    sweep_id = wandb.sweep(SWEEPS[stage], project=PROJECT)
    wandb.agent(sweep_id, function=trial, count=count, project=PROJECT)
    saved = read_json(PARAMS)
    saved[name] = best["params"]
    write_json(PARAMS, saved)
    print(f"Best {metric}: {best['score']:.4f} (starting parameters: {start:.4f})")
    print(json.dumps(best["params"], indent=2))


def test_once(table, panel, run):
    if TEST_REPORT.exists():
        print("2024 was already evaluated; reusing models/test_2024.json")
        return read_json(TEST_REPORT)
    train, test = table[table["year"] < TEST_YEAR], table[table["year"] == TEST_YEAR]
    _, _, p, _ = stage1_probabilities("lightgbm", params_for("lightgbm"), table, TEST_YEAR)
    count, _ = m.fit_count(params_for("count"), train)
    expected = p * (1 + m.extra_medals(count, test))
    report = {"lightgbm": evaluate(test, p, expected, panel, TEST_YEAR)}
    for name in m.BASELINES:
        base_p, base_expected = m.baseline(name, train, test)
        report[name] = evaluate(test, base_p, base_expected, panel, TEST_YEAR)
    write_json(TEST_REPORT, report)

    bins = pd.DataFrame({"p": p, "won": test["won"].to_numpy()})
    bins = bins.groupby(pd.cut(bins["p"], np.linspace(0, 1, 11)), observed=True).mean()
    totals = test.assign(expected=m.scale_to_available(test, expected, panel, TEST_YEAR))
    totals = totals.groupby("noc")[["medals", "expected"]].sum().sort_values("medals", ascending=False)
    run.log({
        "test_2024_countries": wandb.Table(dataframe=totals.reset_index()),
        "test_2024_calibration": wandb.plot.line(
            wandb.Table(dataframe=bins.rename(columns={"p": "predicted", "won": "observed"}).reset_index(drop=True)),
            "predicted", "observed", title="Calibration on 2024",
        ),
    })
    return report


def link(run, artifact, target):
    try:
        run.link_artifact(artifact, target, aliases=["production"])
        print(f"Linked {artifact.name} to {target}")
    except Exception as error:
        print(f"Could not link to {target}: {error}")


def final():
    panel = load("panel")
    table = model_table(panel)
    with wandb.init(project=PROJECT, job_type="final", config={name: params_for(name) for name in ["lightgbm", "count"]}) as run:
        report = test_once(table, panel, run)
        run.summary.update({f"test_{key}": value for key, value in report["lightgbm"].items()})
        print(pd.DataFrame(report).T.round(4).to_string())

        classifier, _ = m.fit_classifier("lightgbm", params_for("lightgbm"), table)
        calibrator = m.fit_calibrator("lightgbm", params_for("lightgbm"), table, FORECAST_YEAR)
        count, _ = m.fit_count(params_for("count"), table)
        MODELS.mkdir(exist_ok=True)
        joblib.dump({
            "classifier": classifier, "calibrator": calibrator, "count": count, "features": FEATURES,
            "sports": list(table["sport"].cat.categories), "trained_until": int(table["year"].max()),
        }, MODEL_FILE, compress=3)

        artifact = wandb.Artifact("medal-model", type="model", metadata=report["lightgbm"])
        for path in [MODEL_FILE, PARAMS, TEST_REPORT]:
            if path.exists():
                artifact.add_file(str(path))
        try:
            data = run.use_artifact("processed-data:latest")
            link(run, data, DATA_REGISTRY)
        except Exception as error:
            print(f"Could not use the processed data artifact: {error}")
        link(run, run.log_artifact(artifact), MODEL_REGISTRY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare")
    sweeper = commands.add_parser("sweep")
    sweeper.add_argument("stage", choices=list(SWEEPS))
    sweeper.add_argument("--count", type=int, default=30)
    commands.add_parser("final")
    args = parser.parse_args()
    if args.command == "compare":
        compare()
    elif args.command == "sweep":
        sweep(args.stage, args.count)
    else:
        final()
