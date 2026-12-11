import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())["prepare"]
    frame = pd.read_csv("data/validated/ai4i2020.csv", usecols=[*FEATURES, TARGET])
    train, test = train_test_split(frame, stratify=frame[TARGET], **params)

    directory = Path("data/processed")
    directory.mkdir(parents=True, exist_ok=True)
    balance = {}
    for name, split in (("train", train), ("test", test)):
        split.to_csv(directory / f"{name}.csv", index=False)
        counts = split[TARGET].value_counts().reindex([0, 1], fill_value=0)
        balance[name] = {"no_failure": int(counts[0]), "failure": int(counts[1])}
    (directory / "class_balance.json").write_text(json.dumps(balance, indent=2) + "\n")
    print(json.dumps(balance, indent=2))


if __name__ == "__main__":
    main()
