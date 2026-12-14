"""Serving metrics with bounded label values and a separate replay window."""

import os

from prometheus_client import Counter, Histogram, Summary, make_asgi_app

REQUESTS = Counter("ai4i_http_requests", "HTTP requests", ["window", "endpoint", "status"])
LATENCY = Histogram("ai4i_http_latency_seconds", "HTTP request latency", ["window", "endpoint"],
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
PREDICTIONS = Counter("ai4i_predictions", "Predictions by label", ["window", "label"])
PROBABILITY = Summary("ai4i_failure_probability", "Failure probabilities", ["window"])
METRICS_APP = make_asgi_app()


def monitoring_window(request):
    value = request.headers.get("X-Replay-Window")
    if os.getenv("AI4I_MONITORING_REPLAY") == "1" and value in {"normal", "drift"}:
        return value
    return "live"
