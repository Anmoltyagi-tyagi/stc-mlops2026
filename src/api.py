"""Validated serving and weighted routing for the AI4I registry models."""

import json
import logging
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import yaml
from fastapi import FastAPI, Request
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from src.monitoring import LATENCY, METRICS_APP, PREDICTIONS, PROBABILITY, REQUESTS, monitoring_window

MODEL_NAME = "ai4i-clf"
CONTRACT = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "data_contract.yaml").read_text()
)["columns"]
ProductType = StrEnum("ProductType", {value: value for value in CONTRACT["Type"]["values"]})
AUDIT = logging.getLogger("uvicorn.error")


def measurement(name):
    limits = CONTRACT[name]
    return Field(alias=name, ge=limits["min"], le=limits["max"])


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    product_type: ProductType = Field(alias="Type")
    air_temperature: float = measurement("Air temperature [K]")
    process_temperature: float = measurement("Process temperature [K]")
    rotational_speed: int = measurement("Rotational speed [rpm]")
    torque: float = measurement("Torque [Nm]")
    tool_wear: int = measurement("Tool wear [min]")


class Prediction(BaseModel):
    failure_probability: float = Field(ge=0, le=1)
    predicted_label: int = Field(ge=0, le=1)
    model_version: str
    model_alias: str
    request_id: str


@dataclass(frozen=True)
class LoadedModel:
    version: str
    estimator: object


def load_model(client, alias):
    version = str(client.get_model_version_by_alias(MODEL_NAME, alias).version)
    estimator = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")
    if str(client.get_model_version_by_alias(MODEL_NAME, alias).version) != version:
        raise RuntimeError(f"The {alias} alias changed during API startup.")
    return LoadedModel(version, estimator)


@asynccontextmanager
async def lifespan(app):
    weight = float(os.getenv("CANARY_WEIGHT", "0"))
    if not 0 <= weight <= 1:
        raise ValueError("CANARY_WEIGHT must be between 0 and 1.")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    app.state.models = {"champion": load_model(client, "champion")}
    if weight:
        app.state.models["challenger"] = load_model(client, "challenger")
        if app.state.models["challenger"].version == app.state.models["champion"].version:
            raise RuntimeError("Champion and challenger aliases must point to distinct versions.")
    app.state.canary_weight = weight
    yield


app = FastAPI(title="STC-MLOps2026 · AI4I API", version="0.1", lifespan=lifespan)


app.mount("/metrics", METRICS_APP)


@app.middleware("http")
async def record_http_metrics(request, call_next):
    path = request.url.path
    if path not in {"/health", "/predict"}:
        return await call_next(request)
    window = monitoring_window(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(window, path, status).inc()
        LATENCY.labels(window, path).observe(time.perf_counter() - start)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "champion_version": request.app.state.models["champion"].version,
        "challenger_version": (
            request.app.state.models["challenger"].version
            if request.app.state.canary_weight else None
        ),
        "canary_weight": request.app.state.canary_weight,
    }


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictionInput, request: Request):
    state = request.app.state
    alias = "challenger" if random.random() < state.canary_weight else "champion"
    selected = state.models[alias]
    row = pd.DataFrame([payload.model_dump(mode="json", by_alias=True)])
    probability = float(selected.estimator.predict_proba(row)[0, 1])
    label = int(probability >= selected.estimator.threshold)
    window = monitoring_window(request)
    PREDICTIONS.labels(window, str(label)).inc()
    PROBABILITY.labels(window).observe(probability)
    result = Prediction(
        failure_probability=probability, predicted_label=label,
        model_version=selected.version, model_alias=alias, request_id=uuid.uuid4().hex,
    )
    AUDIT.info("prediction_audit %s", json.dumps({
        "request_id": result.request_id, "model_alias": alias, "model_version": selected.version,
    }))
    return result
