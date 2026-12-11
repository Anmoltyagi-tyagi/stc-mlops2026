"""Train a baseline failure classifier on data/processed/train.csv and report test metrics.

usage: python src/train.py
Assignment 1, task 5: add MLflow logging here (params, metrics, confusion matrix, DVC data-version tag).
"""
import json
import pathlib

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TARGET = "Machine failure"


def main():
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    X_tr, y_tr = train.drop(columns=TARGET), train[TARGET]
    X_te, y_te = test.drop(columns=TARGET), test[TARGET]

    if p["model"] == "logistic_regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    else:
        model = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                       class_weight="balanced", random_state=p["seed"], n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "recall_failure": recall_score(y_te, pred),
    }
    # TODO (Assignment 1): log params, metrics, confusion matrix and the dvc.lock md5 to MLflow.
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
