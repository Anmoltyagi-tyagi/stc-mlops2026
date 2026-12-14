#!/bin/bash
set -euo pipefail
out=outputs/assignment4
mkdir -p "$out"
cleanup() {
  docker compose logs --no-color > "$out/compose.log" 2>&1 || true
  docker compose down > /dev/null 2>&1 || true
  kill "${api_pid:-}" "${mlflow_pid:-}" 2>/dev/null || true
}
trap cleanup EXIT
wait_for() {
  for i in {1..90}; do
    if curl -fsS "$1" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}
{
  uname -srm
  python --version
  docker --version
  docker compose version
} > "$out/environment.txt"
docker compose up -d 2>&1 | tee "$out/compose-start.log"
docker build -f Dockerfile.edge -t ai4i-edge:a4 . > "$out/edge-build.log" 2>&1 &
image_pid=$!
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 --port 5000 --workers 1 > "$out/mlflow.log" 2>&1 &
mlflow_pid=$!
wait_for http://127.0.0.1:5000/health
for attempt in {1..3}; do
  if python scripts/get_data.py; then break; fi
  sleep 3
done
python -m src.assignment2_flow > "$out/champion.log" 2>&1
uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log > "$out/api.log" 2>&1 &
api_pid=$!
wait_for http://127.0.0.1:8000/health
wait_for http://127.0.0.1:3000/api/health
wait_for http://127.0.0.1:9090/-/ready
wait "$image_pid"
docker run --rm --cpus=1 --memory=512m --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/data/processed,target=/app/data/processed,readonly" \
  --mount "type=bind,source=$PWD/$out,target=/app/outputs/assignment4" \
  ai4i-edge:a4 2>&1 | tee "$out/edge-console.log"
python -m scripts.assignment4_monitor | tee "$out/trigger-console.log"
curl -fsS http://127.0.0.1:8000/metrics/ > "$out/metrics-final.txt"
