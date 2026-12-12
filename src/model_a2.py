"""Feature policy and deterministic model selection for Assignment 2."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "Machine failure"
NUMERIC = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURES = [*NUMERIC, "Type"]
RECALL_FLOOR = 0.55
PRECISION_FLOOR = 0.50
SEED = 7
N_TRIALS = 24


@dataclass(frozen=True)
class TuningResult:
    model: object
    best: optuna.trial.FrozenTrial
    test: pd.DataFrame
    trials: pd.DataFrame


def check_air_temperature(frame):
    """Reject missing and non-Kelvin readings in the AI4I operating window."""
    temperature = frame["Air temperature [K]"]
    if not temperature.between(295, 305).all():
        raise ValueError("Air temperature must be within 295–305 K.")


def feature_transformer():
    # Fixed categories keep monotonic constraints aligned across all folds.
    return ColumnTransformer([
        ("measurements", "passthrough", NUMERIC),
        ("type", OneHotEncoder(categories=[["H", "L", "M"]], handle_unknown="ignore",
                               sparse_output=False), ["Type"]),
    ], remainder="drop")


def build_estimator(params):
    family = params["family"]
    kwargs = {key[len(family) + 1:]: value for key, value in params.items()
              if key.startswith(family + "_")}
    monotonic = [0, 0, 0, 1, 1, 0, 0, 0]
    if family == "rf":
        estimator = RandomForestClassifier(
            **kwargs, monotonic_cst=monotonic, n_jobs=1, random_state=SEED,
        )
    else:
        estimator = HistGradientBoostingClassifier(
            **kwargs, monotonic_cst=monotonic, early_stopping=False, random_state=SEED,
        )
    return make_pipeline(feature_transformer(), estimator)


def choose_threshold(actual, probabilities):
    precision, recall, thresholds = precision_recall_curve(actual, probabilities)
    feasible = np.flatnonzero(precision[:-1] >= PRECISION_FLOOR)
    if not len(feasible):
        return 1.0, 0.0, 0.0
    index = max(feasible, key=lambda i: (recall[i], precision[i], thresholds[i]))
    return float(thresholds[index]), float(precision[index]), float(recall[index])


def sample_params(trial):
    family = trial.suggest_categorical("family", ["rf", "hgb"])
    if family == "rf":
        trial.suggest_int("rf_n_estimators", 60, 140, step=20)
        trial.suggest_int("rf_max_depth", 5, 16)
        trial.suggest_int("rf_min_samples_leaf", 2, 10)
        trial.suggest_categorical("rf_class_weight", [None, "balanced"])
    else:
        trial.suggest_int("hgb_max_iter", 80, 180, step=20)
        trial.suggest_int("hgb_max_leaf_nodes", 7, 31, step=4)
        trial.suggest_int("hgb_min_samples_leaf", 10, 35, step=5)
        trial.suggest_float("hgb_learning_rate", 0.03, 0.2, log=True)
        trial.suggest_categorical("hgb_class_weight", [None, "balanced"])
    return trial.params


def tune(callback=None):
    train = pd.read_csv(Path("data/processed/train.csv"))
    test = pd.read_csv(Path("data/processed/test.csv"))
    for frame in (train, test):
        check_air_temperature(frame)
    fit, validation = train_test_split(
        train, test_size=0.25, random_state=SEED, stratify=train[TARGET],
    )

    def objective(trial):
        params = sample_params(trial)
        candidate = build_estimator(params).fit(fit[FEATURES], fit[TARGET])
        scores = candidate.predict_proba(validation[FEATURES])[:, 1]
        threshold, precision, recall = choose_threshold(validation[TARGET], scores)
        trial.set_user_attr("precision", precision)
        trial.set_user_attr("threshold", threshold)
        if callback is not None:
            callback(trial.number, params, threshold, precision, recall)
        return recall if precision >= PRECISION_FLOOR else 0.0

    # Seeded search with the two model families explicitly represented.
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    for family in ("rf", "hgb"):
        study.enqueue_trial({"family": family})
    study.optimize(objective, n_trials=N_TRIALS)
    eligible = [t for t in study.trials if t.user_attrs["precision"] >= PRECISION_FLOOR]
    if not eligible:
        raise RuntimeError("No trial achieved validation precision of at least 0.50.")
    best = max(eligible, key=lambda t: (t.value, t.user_attrs["precision"], -t.number))
    model = FixedThresholdClassifier(
        build_estimator(best.params), threshold=best.user_attrs["threshold"],
        response_method="predict_proba",
    ).fit(fit[FEATURES], fit[TARGET])
    rows = [{"trial": t.number, "family": t.params["family"], "validation_recall": t.value,
             "validation_precision": t.user_attrs["precision"],
             "threshold": t.user_attrs["threshold"]} for t in study.trials]
    return TuningResult(model, best, test, pd.DataFrame(rows))


def test_set_metrics(model, test):
    actual = test[TARGET]
    predictions = model.predict(test[FEATURES])
    return {
        "test_accuracy": float(accuracy_score(actual, predictions)),
        "test_precision": float(precision_score(actual, predictions, zero_division=0)),
        "test_recall": float(recall_score(actual, predictions, zero_division=0)),
        "test_f1": float(f1_score(actual, predictions, zero_division=0)),
    }
