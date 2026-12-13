"""Record real curl calls from the running image and render their terminal transcript."""

import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts.assignment3_sample import SAMPLE


def capture(host, destination):
    cases = [
        ("GET", "/health", None, 200),
        ("POST", "/predict", SAMPLE, 200),
        ("POST", "/predict", {**SAMPLE, "Torque [Nm]": -4}, 422),
    ]
    lines = []
    for verb, path, data, status in cases:
        cmd = ["curl", "-sS", "-w", "\n%{http_code}", "-X", verb, host + path]
        if data is not None:
            cmd += ["-H", "Content-Type: application/json", "--data", json.dumps(data)]
        output = subprocess.check_output(cmd, text=True)
        body, code = output.rsplit("\n", maxsplit=1)
        assert int(code) == status, output
        parsed = json.loads(body)
        label = f"$ curl {verb} {path}"
        if data is not None:
            label += f"  [Torque [Nm] = {data['Torque [Nm]']}]"
        lines.append(f"{label}\nHTTP {code}\n{json.dumps(parsed, indent=2)}")

    document = "\n\n".join(lines)
    (destination / "http-smoke.txt").write_text(document + "\n")
    with sync_playwright() as p:
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        browser = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 840, "height": 1000}, device_scale_factor=2)
        page.set_content('''<!doctype html><meta charset="utf-8">
<style>body{margin:0;background:#111827;color:#f2f5fa;font:16px/1.45 monospace}
header{background:#284358;padding:13px 18px;font-weight:bold}
pre{margin:0;padding:16px 18px;white-space:pre-wrap}</style>
<header>stc-mlops2026 · Assignment 3 · ai4i-api:0.1 · curl transcript</header>
<pre>''' + html.escape(document) + "</pre>")
        page.screenshot(path=str(destination / "http-smoke.png"), full_page=True)
    print(document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--directory", type=Path, default=Path("outputs/assignment3"))
    args = parser.parse_args()
    capture(args.host, args.directory)
