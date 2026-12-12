"""Prepare the DVC inputs, run the tracked search and promote its winner."""

import json
import subprocess
import sys

import mlflow
import pandas as pd
from mlflow import MlflowClient
from prefect import flow, get_run_logger, task

from src.model_a2 import FEATURES, PRECISION_FLOOR, RECALL_FLOOR, TARGET
from src.search_a2 import DIRECTORY, configure_tracking
from src.train import run_tuned

MODEL_NAME = "ai4i-clf"
ALIAS = "champion"


@task(name="validate-and-prepare")
def validate_and_prepare():
    subprocess.run([sys.executable, "scripts/get_data.py"], check=True)
    subprocess.run(["dvc", "repro", "--force", "prepare"], check=True)


@task(name="train-and-tune")
def train():
    return run_tuned()


@task(name="register-and-score")
def register(result):
    configure_tracking()
    if result["precision"] < PRECISION_FLOOR or result["test_recall"] <= RECALL_FLOOR:
        raise ValueError("The selected model did not meet the promotion criteria.")
    version = mlflow.register_model(result["model_uri"], MODEL_NAME, await_registration_for=60)
    client = MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version.version, "search_parent_run", result["parent_run_id"])
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    uri = f"models:/{MODEL_NAME}@{ALIAS}"
    champion = mlflow.sklearn.load_model(uri)
    sample = pd.read_csv("data/processed/test.csv").head(5)
    rows = pd.DataFrame({
        "test_row": sample.index + 1,
        "actual": sample[TARGET],
        "predicted": champion.predict(sample[FEATURES]),
        "failure_probability": champion.predict_proba(sample[FEATURES])[:, 1],
    })
    rows.to_csv(DIRECTORY / "champion_scores.csv", index=False)
    summary = {"version": version.version, "alias_uri": uri, "rows": rows.to_dict(orient="records")}
    (DIRECTORY / "champion.json").write_text(json.dumps(summary, indent=2) + "\n")
    get_run_logger().info("Loaded %s version %s and scored %d rows:\n%s",
                          uri, version.version, len(rows), rows.to_string(index=False))
    return summary


@flow(name="assignment-2-ai4i-promotion", log_prints=True)
def assignment2():
    validate_and_prepare()
    return register(train())


if __name__ == "__main__":
    assignment2()
