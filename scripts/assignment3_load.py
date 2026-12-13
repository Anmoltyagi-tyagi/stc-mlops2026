"""Measure two minutes at full concurrency after Locust completes the ramp."""

import argparse
import csv
import json
import time
from pathlib import Path

import gevent
from locust.env import Environment

from locustfile import InferenceUser


def measure(host, users, duration, directory):
    env = Environment(user_classes=[InferenceUser], host=host)
    runner = env.create_local_runner()
    try:
        runner.start(users, spawn_rate=100)
        deadline = time.monotonic() + 30
        while runner.user_count != users:
            if time.monotonic() > deadline:
                raise RuntimeError("Locust did not reach the requested concurrency.")
            gevent.sleep(0.1)
        gevent.sleep(2)
        env.stats.reset_all()
        start = time.monotonic()
        timeline = []
        for second in range(2, duration + 1, 2):
            gevent.sleep(max(0, start + second - time.monotonic()))
            total = env.stats.total
            timeline.append({
                "seconds": second, "users": runner.user_count,
                "rps": total.num_requests / (time.monotonic() - start),
                "p95_ms": total.get_response_time_percentile(0.95),
            })
        elapsed = time.monotonic() - start
        total = env.stats.total
        result = {
            "users": users, "seconds": round(elapsed, 3), "requests": total.num_requests,
            "failures": total.num_failures, "rps": total.num_requests / elapsed,
            "median_ms": total.median_response_time,
            "p95_ms": total.get_response_time_percentile(0.95),
            "p99_ms": total.get_response_time_percentile(0.99),
            "error_rate": total.fail_ratio,
        }
    finally:
        runner.quit()
    with (directory / f"locust-{users}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=timeline[0].keys())
        writer.writeheader()
        writer.writerows(timeline)
    (directory / f"locust-{users}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if not result["requests"] or result["users"] != timeline[-1]["users"]:
        raise RuntimeError("The load test did not maintain the requested traffic.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--users", type=int, required=True)
    parser.add_argument("--duration", type=int, default=120, choices=range(2, 601, 2))
    parser.add_argument("--directory", type=Path, default=Path("outputs/assignment3"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    measure(args.host, args.users, args.duration, args.directory)
