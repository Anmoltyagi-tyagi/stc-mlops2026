"""Train and register a deliberately shallower version of the Assignment 2 model."""

import json

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import FixedThresholdClassifier, train_test_split

from src.model_a2 import FEATURES, PRECISION_FLOOR, SEED, TARGET, build_estimator, choose_threshold
from src.model_a2 import test_set_metrics as evaluate
from src.search_a2 import EXPERIMENT, configure_tracking
from src.train import data_version

MODEL_NAME = "ai4i-clf"


def register_challenger():
    configure_tracking()
    client = MlflowClient()
    champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    parent = client.get_run(champion_version.tags["search_parent_run"])
    params = {key: value for key, value in parent.data.params.items()
              if key == "family" or key.startswith(("rf_", "hgb_"))}
    for key, value in params.items():
        if key != "family":
            params[key] = json.loads(value) if value != "None" and value != "balanced" else (
                None if value == "None" else value
            )
    knob = {"rf": "rf_max_depth", "hgb": "hgb_max_leaf_nodes"}[params["family"]]
    previous = params[knob]
    params[knob] = min(8, previous - 1)
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    fit, validation = train_test_split(
        train, test_size=0.25, random_state=SEED, stratify=train[TARGET],
    )
    candidate = build_estimator(params).fit(fit[FEATURES], fit[TARGET])
    threshold, precision, recall = choose_threshold(
        validation[TARGET], candidate.predict_proba(validation[FEATURES])[:, 1],
    )
    if precision < PRECISION_FLOOR:
        raise RuntimeError("The challenger did not meet the validation precision floor.")
    model = FixedThresholdClassifier(
        build_estimator(params), threshold=threshold, response_method="predict_proba",
    ).fit(fit[FEATURES], fit[TARGET])
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    example = test[FEATURES].head(5)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="assignment-3-challenger") as run:
        mlflow.log_params({**params, "decision_threshold": threshold, "champion_version": champion_version.version})
        mlflow.log_metrics({"validation_precision": precision, "validation_recall": recall, **evaluate(model, test)})
        mlflow.set_tag("dvc_data_md5", data_version())
        info = mlflow.sklearn.log_model(
            model, name="assignment3-challenger", serialization_format="cloudpickle",
            signature=infer_signature(example, model.predict(example)), input_example=example,
        )
    new = mlflow.register_model(info.model_uri, MODEL_NAME, await_registration_for=60)
    client.set_model_version_tag(MODEL_NAME, new.version, knob, str(params[knob]))
    client.set_model_version_tag(MODEL_NAME, new.version, "challenger_run", run.info.run_id)
    client.set_model_version_tag(MODEL_NAME, champion_version.version, knob, str(previous))
    client.set_registered_model_alias(MODEL_NAME, "challenger", new.version)
    return {
        "parameter": knob, "champion_value": previous, "challenger_value": params[knob],
        "champion_version": str(champion_version.version), "challenger_version": str(new.version),
        "challenger_run": run.info.run_id, "validation_precision": precision, "validation_recall": recall,
        "champion_metrics": evaluate(champion, test), "challenger_metrics": evaluate(model, test),
    }


if __name__ == "__main__":
    print(json.dumps(register_challenger(), indent=2))
