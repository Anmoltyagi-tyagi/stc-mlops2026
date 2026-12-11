"""Validate data/raw/ai4i2020.csv against the data contract and exit non-zero on bad data.

usage: python src/validate.py [path/to/file.csv]
Assignment 1, task 3: replace these plain checks with at least five Great Expectations
expectations taken from your data_contract.yaml.
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "raw" / "ai4i2020.csv"

# Starter checks only. Extend them from your data contract.
RANGES = {
    "Air temperature [K]": (295, 305),
    "Process temperature [K]": (305, 315),
}


def main(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    errors = []
    if not df["Type"].isin(["L", "M", "H"]).all():
        errors.append("Type has values outside L, M, H (or missing values)")
    for col, (lo, hi) in RANGES.items():
        bad = (~df[col].between(lo, hi)).sum()
        if bad:
            errors.append(f"{col}: {bad} rows outside [{lo}, {hi}]")
    # TODO: torque, rotational speed and tool wear ranges; no nulls; unique UDI; ...
    if errors:
        print("VALIDATION FAILED")
        print("\n".join(f" - {e}" for e in errors))
        sys.exit(1)
    print(f"Validation passed: {len(df)} rows")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
