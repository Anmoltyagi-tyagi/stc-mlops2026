import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "Machine failure"
TRACKING = Path("tracking")
OUTPUTS = Path("outputs")


def data_version():
    lock = yaml.safe_load(Path("dvc.lock").read_text())
    raw = next(
        dep for dep in lock["stages"]["validate"]["deps"]
        if dep["path"] == "data/raw/ai4i2020.csv"
    )
    with Path("data/validated/ai4i2020.csv").open("rb") as stream:
        validated_md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if validated_md5 != raw["md5"]:
        raise RuntimeError("Validated CSV hash differs from the raw dependency in dvc.lock")
    return raw["md5"]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    version = data_version()
    params = yaml.safe_load(Path("params.yaml").read_text())
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    preprocess = ColumnTransformer(
        [("type", OneHotEncoder(handle_unknown="ignore"), ["Type"])],
        remainder="passthrough",
    )
    forest = RandomForestClassifier(**params["train"], n_jobs=1)
    model = make_pipeline(preprocess, forest)
    model.fit(train.drop(columns=TARGET), train[TARGET])
    predicted = model.predict(test.drop(columns=TARGET))
    actual = test[TARGET]

    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "f1_failure": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
        "recall_failure": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
    }
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    OUTPUTS.mkdir(exist_ok=True)
    TRACKING.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUTS / "model.joblib")
    plot = ConfusionMatrixDisplay(matrix, display_labels=["No failure", "Failure"])
    plot.plot(cmap="Blues", colorbar=False)
    plot.figure_.tight_layout()
    image = OUTPUTS / "confusion_matrix.png"
    plot.figure_.savefig(image, dpi=160)
    plt.close(plot.figure_)

    mlflow.set_tracking_uri(f"sqlite:///{(TRACKING / 'mlflow.db').resolve().as_posix()}")
    experiment = "STC-A1-AnmolTyagi-S24CSEU0634"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(TRACKING / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="ai4i-random-forest-baseline") as run:
        mlflow.log_params({"model": "RandomForestClassifier", **params["train"],
                           "test_size": params["prepare"]["test_size"],
                           "split_seed": params["prepare"]["random_state"]})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("dvc_data_md5", version)
        mlflow.log_artifact(str(image))
        write_json(OUTPUTS / "run.json", {
            "experiment": experiment,
            "experiment_id": run.info.experiment_id,
            "run_id": run.info.run_id,
            "dvc_data_md5": version,
            "confusion_matrix": matrix.tolist(),
        })
    write_json(OUTPUTS / "metrics.json", metrics)
    print(f"MLflow experiment: {experiment}")
    print(f"MLflow run: {run.info.run_id}")
    print(f"DVC data MD5: {version}")
    print(json.dumps(metrics, indent=2))
    print(f"Confusion matrix (actual rows, predicted columns): {matrix.tolist()}")


def run_tuned():
    from src.search_a2 import train_tuned

    return train_tuned(data_version())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run the Assignment 2 MLflow search.")
    if parser.parse_args().tune:
        print(json.dumps(run_tuned(), indent=2))
    else:
        main()
