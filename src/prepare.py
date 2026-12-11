"""Split the raw AI4I data into train and test sets (stratified on Machine failure).

usage: python src/prepare.py   ->  data/processed/train.csv, data/processed/test.csv
"""
import pathlib

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ai4i2020.csv"
OUT = ROOT / "data" / "processed"

TARGET = "Machine failure"
# Failure-mode columns describe the failure itself: using them as features is target leakage.
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]
IDS = ["UDI", "Product ID"]


def main():
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]
    df = pd.read_csv(RAW, encoding="utf-8-sig")
    df = df.drop(columns=IDS + LEAKY)
    df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
    train, test = train_test_split(df, test_size=p["test_size"], random_state=p["seed"], stratify=df[TARGET])
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(f"train={len(train)} test={len(test)} failure rate={df[TARGET].mean():.3%}")


if __name__ == "__main__":
    main()
