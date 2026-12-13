#!/usr/bin/env bash
set -euo pipefail
destination=outputs/assignment3
mkdir -p "$destination"
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 --port 5000 --workers 1 > "$destination/mlflow-server.log" 2>&1 &
registry_pid=$!
cleanup() {
  docker logs ai4i-canary > "$destination/canary-container.log" 2>&1 || true
  docker rm -f ai4i-baseline ai4i-canary >/dev/null 2>&1 || true
  kill "$registry_pid" 2>/dev/null || true
}
trap cleanup EXIT

wait_for() {
  for attempt in {1..90}; do
    if curl -fsS "$1" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}

docker build -t ai4i-api:0.1 . 2>&1 | tee "$destination/docker-build.log"
docker image inspect ai4i-api:0.1 --format '{{.Id}} {{.Size}}' | tee "$destination/image.txt"
{
  uname -srm
  python --version
  docker --version
  locust --version
  nproc
  google-chrome --version
} 2>&1 | tee "$destination/environment.txt"

wait_for http://127.0.0.1:5000/health
for attempt in {1..3}; do
  if python scripts/get_data.py; then break; fi
  sleep 5
done
python -m src.assignment2_flow > "$destination/champion-flow.log" 2>&1
python -m src.register_challenger > "$destination/challenger.log" 2>&1
python - <<'PY'
import json
from pathlib import Path

directory = Path("outputs/assignment3")
text = (directory / "challenger.log").read_text()
start = text.index('{\n  "parameter"')
(directory / "challenger.json").write_text(json.dumps(json.loads(text[start:]), indent=2) + "\n")
PY

# GitHub's Linux runner supports host networking. MLflow stays bound to loopback.
docker run -d --name ai4i-baseline --network host \
  -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 -e CANARY_WEIGHT=0 ai4i-api:0.1 | tee "$destination/baseline.cid"
wait_for http://127.0.0.1:8000/health
python -m scripts.assignment3_evidence
for users in 10 50 100; do
  python -m scripts.assignment3_load --users "$users"
done
docker stop ai4i-baseline >/dev/null
docker run -d --name ai4i-canary --network host \
  -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 -e CANARY_WEIGHT=0.10 ai4i-api:0.1 | tee "$destination/canary.cid"
wait_for http://127.0.0.1:8000/health
python -m scripts.assignment3_canary
docker logs ai4i-canary > "$destination/canary-container.log" 2>&1
python -m scripts.assignment3_canary --audit-log "$destination/canary-container.log" | tee "$destination/canary-audit.txt"
