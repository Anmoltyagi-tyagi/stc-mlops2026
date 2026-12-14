"""Replay raw windows, capture Grafana and issue an Evidently retraining request."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
import pandas as pd
import plotly.graph_objects as go
from playwright.sync_api import sync_playwright
import requests

from src.model_a2 import FEATURES

OUT = Path("outputs/assignment4")
PSI_GATE = .2
TORQUE = "Torque [Nm]"
TEMPERATURES = ["Air temperature [K]", "Process temperature [K]"]


def grafana_capture(window):
    # Wait for two Prometheus scrapes after the last completed prediction.
    time.sleep(5)
    with sync_playwright() as driver:
        chrome = shutil.which("google-chrome")
        browser = driver.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 850}, device_scale_factor=2)
        page.goto(f"http://127.0.0.1:3000/d/ai4i-a4/ai4i-monitoring?var-window={window}&kiosk",
                  wait_until="networkidle", timeout=30000)
        page.get_by_text("HTTP 422 rejections", exact=True).first.wait_for(timeout=18000)
        page.get_by_text("Mean failure probability (accepted rows)", exact=True).first.wait_for(timeout=18000)
        page.wait_for_timeout(3200)
        (OUT / f"grafana-{window}.txt").write_text(page.locator("body").inner_text())
        page.screenshot(path=str(OUT / f"grafana-{window}.png"))


def replay(window, frame):
    def send(payload):
        response = requests.post("http://127.0.0.1:8000/predict", json=payload,
                                 headers={"X-Replay-Window": window}, timeout=30)
        probability = response.json()["failure_probability"] if response.status_code == 200 else None
        return response.status_code, probability

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(send, frame.to_dict(orient="records")))
    statuses = Counter(status for status, _ in results)
    assert set(statuses) <= {200, 422}, statuses
    values = [p for _, p in results if p is not None]
    return {"sent": len(frame), "accepted": statuses[200], "rejected_422": statuses[422],
            "mean_accepted_probability": sum(values) / len(values) if values else None}


def calculate(reference, current, window):
    definition = DataDefinition(
        categorical_columns=["Type"], numerical_columns=[c for c in FEATURES if c != "Type"],
    )
    snapshot = Report([ValueDrift(column=c, method="psi", threshold=PSI_GATE) for c in FEATURES])
    report = snapshot.run(Dataset.from_pandas(current, data_definition=definition),
                          Dataset.from_pandas(reference, data_definition=definition))
    report.save_html(str(OUT / f"evidently-{window}.html"))
    data = report.dict()
    (OUT / f"evidently-{window}.json").write_text(json.dumps(data, indent=2))
    scores = {m["config"]["column"]: float(m["value"]) for m in data["metrics"]}
    if window == "drift":
        distribution_plots(report.dump_dict()["widgets"], data["metrics"], scores)
    return scores


def distribution_plots(widgets, metrics, scores):
    metrics_by_column = {m["config"]["column"]: m["id"] for m in metrics}
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            executable_path=shutil.which("google-chrome"), args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1140, "height": 380}, device_scale_factor=2)
        for index, col in enumerate([TORQUE, *TEMPERATURES], 1):
            metric_id = metrics_by_column[col]
            chart = next(
                tab["widget"]["params"]
                for widget in widgets if metric_id in widget.get("linked_metrics", [])
                for tab in widget.get("tabs", []) if tab["title"] == "DATA DISTRIBUTION"
            )
            figure = go.Figure(chart)
            figure.update_layout(title=f"{col} · Evidently PSI {scores[col]:.3f}",
                                 width=1130, height=355, margin=dict(t=52, b=55, l=62, r=24))
            page.set_content(figure.to_html(include_plotlyjs=True, full_html=False))
            page.locator(".main-svg").first.wait_for()
            page.locator(".plotly-graph-div").screenshot(path=str(OUT / f"drift-{index}.png"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv("data/processed/train.csv")[FEATURES]
    normal = pd.read_csv("data/processed/test.csv")[FEATURES].iloc[:1000].copy()
    assert len(normal) == 1000
    shifted = normal.copy()
    shifted[TORQUE] *= 1.15
    shifted[TEMPERATURES] += 3
    metrics = {}
    for window, rows in [("normal", normal), ("drift", shifted)]:
        metrics[window] = replay(window, rows)
        (OUT / "replay.json").write_text(json.dumps(metrics, indent=2) + "\n")
        grafana_capture(window)
    scores = {w: calculate(reference, data, w) for w, data in [("normal", normal), ("drift", shifted)]}
    alerts = {}
    for w, result in scores.items():
        count = sum(value > PSI_GATE for value in result.values())
        fires = result[TORQUE] > PSI_GATE or count >= 3
        alerts[w] = {"torque_psi": result[TORQUE], "features_over_threshold": count,
                     "trigger_fired": fires, "disposition": "review_before_retraining" if fires else "observe"}
        print(f"{w.upper()} {json.dumps(alerts[w])}")
    result = {"training_rows": len(reference), "psi_threshold": PSI_GATE, "scores": scores, "alerts": alerts}
    (OUT / "drift.json").write_text(json.dumps(result, indent=2) + "\n")
    assert alerts["drift"]["trigger_fired"], "Simulated drift did not activate the trigger."


if __name__ == "__main__":
    main()
