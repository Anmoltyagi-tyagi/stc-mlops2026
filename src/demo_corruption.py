from pathlib import Path
from shutil import copy2
from subprocess import run
from tempfile import TemporaryDirectory

import pandas as pd

RAW = Path("data/raw/ai4i2020.csv")
VALIDATED = Path("data/validated/ai4i2020.csv")


def main():
    data = pd.read_csv(RAW)
    data.loc[data.index[:50], "Torque [Nm]"] = -1
    data.loc[data.index[50:70], "Type"] = None
    with TemporaryDirectory(prefix="stc-mlops-a1-corrupt-") as directory:
        repo = Path(directory)
        for path in map(Path, ["dvc.yaml", "params.yaml", "requirements.txt",
                              "data_contract.yaml", "src/validate.py"]):
            destination = repo / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, destination)
        (repo / RAW).parent.mkdir(parents=True)
        data.to_csv(repo / RAW, index=False)

        run(["dvc", "init", "--no-scm"], cwd=repo, check=True, capture_output=True)
        print("Corrupted copy: 50 negative torque values and 20 blank Type cells.")
        print("In isolated repository: dvc repro validate", flush=True)
        result = run(["dvc", "repro", "validate"], cwd=repo, text=True, capture_output=True)
        print(result.stdout, end="")
        # GX writes a progress bar to stderr. Preserve the DVC stage error.
        for line in result.stderr.splitlines():
            if not line.lstrip().startswith("Calculating Metrics:"):
                print(line)
        wrote_output = (repo / VALIDATED).exists()
        print(f"DVC exit code: {result.returncode} | Validated CSV exists: {wrote_output}")
        expected = (
            result.returncode != 0
            and "Validation FAILED" in result.stdout
            and "expect_column_values_to_be_between (50 unexpected rows)" in result.stdout
            and "expect_column_values_to_not_be_null (20 unexpected rows)" in result.stdout
            and not wrote_output
        )
        if not expected:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
