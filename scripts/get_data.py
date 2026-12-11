"""Download the AI4I 2020 Predictive Maintenance Dataset into data/raw/ai4i2020.csv.

Source: UCI Machine Learning Repository, dataset 601 (CC BY 4.0).
usage: python scripts/get_data.py
"""
import io
import pathlib
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"


def main():
    if OUT.exists():
        print(f"Already present: {OUT}")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        OUT.write_bytes(z.read("ai4i2020.csv"))
    rows = OUT.read_text(encoding="utf-8-sig").count("\n") - 1
    print(f"Saved {OUT} ({rows} rows)")


if __name__ == "__main__":
    main()
