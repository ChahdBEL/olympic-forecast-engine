import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRegressor, record_evaluation
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURES, FIRST_MODEL_YEAR, NUMERIC, per_event_ratio

VALIDATION_YEARS = [2016, 2020]
CALIBRATION_FOLDS = 3
SEED = 42

DEFAULTS = {
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 60,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "catboost": {"iterations": 500, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 5.0},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5},
    "logistic_regression": {"alpha": 1.0},
    "count": {"objective": "poisson", "n_estimators": 200, "learning_rate": 0.02, "num_leaves": 7,
              "min_child_samples": 40, "reg_lambda": 1.0},
}


def encoder():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("sport", OneHotEncoder(handle_unknown="ignore"), ["sport"]),
    ])


def fit_classifier(kind, params, train, valid=None):
    x, y, curves = train[FEATURES], train["won"], {}
    if kind == "lightgbm":
        model = LGBMClassifier(**params, subsample_freq=1, random_state=SEED, verbose=-1)
        if valid is None:
            model.fit(x, y)
        else:
            model.fit(x, y, eval_X=(x, valid[FEATURES]), eval_y=(y, valid["won"]), eval_names=["train", "valid"],
                      eval_metric="binary_logloss", callbacks=[record_evaluation(curves)])
        curves = {name: values["binary_logloss"] for name, values in curves.items()}
    elif kind == "catboost":
        model = CatBoostClassifier(**params, random_seed=SEED, verbose=False, allow_writing_files=False,
                                   cat_features=["sport"])
        sets = None if valid is None else (valid[FEATURES].astype({"sport": str}), valid["won"])
        model.fit(x.astype({"sport": str}), y, eval_set=sets, use_best_model=False)
        if valid is not None:
            results = model.get_evals_result()
            curves = {"train": results["learn"]["Logloss"], "valid": results["validation"]["Logloss"]}
    elif kind == "random_forest":
        model = make_pipeline(encoder(), RandomForestClassifier(**params, random_state=SEED, n_jobs=-1))
        model.fit(x, y)
    else:
        model = make_pipeline(encoder(), LogisticRegression(**params, max_iter=2000))
        model.fit(x, y)
    return model, curves


def probabilities(model, table):
    x = table[FEATURES]
    if isinstance(model, CatBoostClassifier):
        x = x.astype({"sport": str})
    return model.predict_proba(x)[:, 1]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(kind, params, table, target_year):
    years = sorted(year for year in table["year"].unique() if FIRST_MODEL_YEAR < year < target_year)
    predictions, outcomes = [], []
    for year in years[-CALIBRATION_FOLDS:]:
        model, _ = fit_classifier(kind, params, table[table["year"] < year])
        held_out = table[table["year"] == year]
        predictions.append(probabilities(model, held_out))
        outcomes.append(held_out["won"].to_numpy())
    return LogisticRegression(alpha=1e-6).fit(logit(np.concatenate(predictions)), np.concatenate(outcomes))


def calibrated(calibrator, p):
    return calibrator.predict_proba(logit(p))[:, 1]


def fit_count(params, train, valid=None):
    rows = train[train["won"] == 1]
    model = LGBMRegressor(**params, random_state=SEED, verbose=-1)
    curves, x, y = {}, rows[FEATURES], rows["medals"] - 1
    if valid is None:
        model.fit(x, y)
    else:
        held_out = valid[valid["won"] == 1]
        model.fit(x, y, eval_X=(x, held_out[FEATURES]), eval_y=(y, held_out["medals"] - 1),
                  eval_names=["train", "valid"], eval_metric="l1", callbacks=[record_evaluation(curves)])
    return model, {name: values["l1"] for name, values in curves.items()}


def extra_medals(model, table):
    return np.clip(model.predict(table[FEATURES]), 0, None)


def scale_to_available(table, expected, panel, year):
    ratio = table["sport"].astype(str).map(per_event_ratio(panel, year)).fillna(3.0)
    available = ratio * table["events"]
    total = pd.Series(expected, index=table.index).groupby(table["sport"].astype(str)).transform("sum")
    factor = (available / total.where(total > 0)).fillna(1.0)
    return expected * factor.to_numpy()


def probability_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
    }


def country_metrics(table, expected):
    totals = pd.DataFrame({"noc": table["noc"].to_numpy(), "actual": table["medals"].to_numpy(),
                           "expected": expected}).groupby("noc")[["actual", "expected"]].sum()
    error = totals["expected"] - totals["actual"]
    return {
        "country_mae": error.abs().mean(),
        "country_rmse": float(np.sqrt((error ** 2).mean())),
        "spearman": spearmanr(totals["actual"], totals["expected"]).statistic,
    }


BASELINES = {
    "previous_games": ("medals_prev1", [-1, 0, 1, 2, 3, np.inf]),
    "three_games_average": ("medals_mean3", [-1, 0, 0.5, 1, 2, np.inf]),
}


def baseline(name, train, test):
    column, edges = BASELINES[name]
    rates = train.groupby(pd.cut(train[column], edges), observed=False)["won"].mean()
    p = pd.cut(test[column], edges).map(rates).astype(float).fillna(train["won"].mean())
    return p.to_numpy(), test[column].to_numpy(dtype=float)
