"""Run the Assignment 2 search against the local MLflow server."""

import json
import os
from pathlib import Path

import matplotlib
import mlflow
from mlflow.models import infer_signature

from src.model_a2 import FEATURES, N_TRIALS, PRECISION_FLOOR, test_set_metrics, tune

matplotlib.use("Agg")
from matplotlib import pyplot as plt

DIRECTORY = Path("outputs/assignment2")
EXPERIMENT = "ai4i-failure"


def configure_tracking():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))


def save_search_plot(trials, best_number, destination):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for family, group in trials.groupby("family"):
        ax.scatter(group["validation_precision"], group["validation_recall"],
                   label={"rf": "Random forest", "hgb": "Histogram gradient boosting"}[family],
                   alpha=0.8, s=43)
    best = trials.loc[trials["trial"] == best_number].iloc[0]
    ax.scatter([best.validation_precision], [best.validation_recall], marker="*", s=200,
               color="#c03c25", label=f"Selected trial {best_number}", zorder=3)
    ax.axvline(PRECISION_FLOOR, color="#53616a", linestyle="--", label="Precision floor")
    ax.set(xlabel="Failure precision on validation set", ylabel="Failure recall on validation set",
           xlim=(0.47, 1.02), ylim=(0, 1.02), title="AI4I validation search")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def train_tuned(data_md5):
    configure_tracking()
    mlflow.set_experiment(EXPERIMENT)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name="optuna-ai4i-search") as parent:
        trial_runs = []

        def log_trial(number, params, threshold, precision, recall):
            with mlflow.start_run(run_name=f"trial-{number:02d}-{params['family']}", nested=True) as run:
                trial_runs.append(run.info.run_id)
                mlflow.log_params({"trial": number, **params, "decision_threshold": threshold})
                mlflow.log_metrics({"validation_precision": precision, "validation_recall": recall})
                mlflow.set_tag("eligible", str(precision >= PRECISION_FLOOR).lower())

        result = tune(log_trial)
        best = result.best
        metrics = test_set_metrics(result.model, result.test)
        example = result.test[FEATURES].head(5)
        model_info = mlflow.sklearn.log_model(
            result.model, name="tuned-ai4i",
            signature=infer_signature(example, result.model.predict(example)),
            input_example=example, serialization_format="cloudpickle",
        )
        mlflow.log_params({"n_trials": N_TRIALS, "precision_floor": PRECISION_FLOOR,
                           "best_trial": best.number, **best.params,
                           "decision_threshold": best.user_attrs["threshold"]})
        mlflow.log_metrics({**metrics, "validation_recall": best.value,
                            "validation_precision": best.user_attrs["precision"]})
        mlflow.set_tag("dvc_data_md5", data_md5)
        plot = DIRECTORY / "optuna_scatter.png"
        csv = DIRECTORY / "trials.csv"
        save_search_plot(result.trials, best.number, plot)
        result.trials.to_csv(csv, index=False)
        mlflow.log_artifact(str(plot))
        mlflow.log_artifact(str(csv))
        output = {
            "experiment_id": parent.info.experiment_id, "parent_run_id": parent.info.run_id,
            "trial_runs": trial_runs, "model_uri": model_info.model_uri,
            "data_md5": data_md5, "selected_trial": best.number, "family": best.params["family"],
            "best_params": best.params, **best.user_attrs, "validation_recall": best.value,
            **metrics,
        }
    (DIRECTORY / "search.json").write_text(json.dumps(output, indent=2) + "\n")
    return output
