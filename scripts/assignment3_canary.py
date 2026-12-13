"""Exercise the canary and reconcile response IDs against the container audit log."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from scripts.assignment3_sample import SAMPLE


def exercise(host, count, destination):
    health = requests.get(f"{host}/health", timeout=10).json()
    assert health["canary_weight"] == 0.1
    assert health["champion_version"] != health["challenger_version"]
    versions = {alias: health[f"{alias}_version"] for alias in ("champion", "challenger")}
    assert all(versions.values())

    def call(_):
        response = requests.post(f"{host}/predict", json=SAMPLE, timeout=20)
        response.raise_for_status()
        payload = response.json()
        assert payload["model_version"] == versions[payload["model_alias"]]
        return payload

    with ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(call, range(count)))
    mix = Counter(row["model_alias"] for row in responses)
    assert 0.06 <= mix["challenger"] / count <= 0.14, mix
    assert len({row["request_id"] for row in responses}) == count
    destination.write_text("\n".join(json.dumps(row) for row in responses) + "\n", encoding="utf-8")
    return {"total": count, "models": {alias: {"version": versions[alias], "count": mix[alias]}
                                     for alias in versions}}


def audit(responses, container_log):
    prefix = "prediction_audit "
    logged = {}
    for line in container_log.read_text().splitlines():
        if prefix in line:
            entry = json.loads(line.split(prefix, maxsplit=1)[1])
            if entry["request_id"] in logged:
                raise ValueError("A request ID was logged twice.")
            logged[entry["request_id"]] = entry
    expected = [json.loads(line) for line in responses.read_text().splitlines()]
    for entry in expected:
        actual = logged[entry["request_id"]]
        assert actual["model_alias"] == entry["model_alias"]
        assert actual["model_version"] == entry["model_version"]
    print(f"Matched {len(expected)} response IDs, aliases and model versions to the container audit log.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("outputs/assignment3"))
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--audit-log", type=Path)
    args = parser.parse_args()
    output = args.directory / "canary-responses.jsonl"
    if args.audit_log:
        audit(output, args.audit_log)
    else:
        result = exercise(args.host, args.count, output)
        (args.directory / "canary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
