# STC-MLOps2026 Template Repository

**Machine Learning Operations (MLOps) for Industrial Deployment**
5-Day Online Short Term Program, 11 to 15 December 2026
School of Computer Science Engineering & Technology (SCSET), Bennett University, in collaboration with the University of Essex, UK. Technology partner: Airimation Technologies.

All labs and assignments this week build **one project**: predicting milling-machine failure from the
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI Machine Learning Repository, 10,000 machine cycles, target `Machine failure`).

## Today's lab (Day 1): Break the Model

Open the notebook in Google Colab, no installation needed:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gtiiitl-ship-it/stc-mlops2026-template/blob/main/notebooks/day1_break_the_model.ipynb)

Or open `notebooks/day1_break_the_model.ipynb` in your own set-up (below).

## Set-up (choose one)

**Option 1: GitHub Codespaces (recommended, nothing to install)**
1. Click **Use this template → Create a new repository** to make your own copy (you need it for the assignments).
2. In your copy, click **Code → Codespaces → Create codespace on main**.
3. Wait for set-up to finish: it installs `requirements.txt` and downloads the dataset automatically.

**Option 2: Your laptop (Python 3.12)**
```bash
git clone <your copy of this repository>
cd <repository folder>
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py
```

**Option 3: Google Colab**
Use the Colab button above for the Day 1 lab. For the assignments you will also need Git and DVC, so Option 1 or 2 is better.

**Check that everything works** (post a screenshot of this in the program WhatsApp group):
```bash
python --version
git --version
dvc --version
mlflow --version
python src/validate.py
```

## What is in this repository

| Path | Purpose |
|---|---|
| `notebooks/day1_break_the_model.ipynb` | Day 1 guided lab |
| `scripts/get_data.py` | Downloads the dataset into `data/raw/ai4i2020.csv` |
| `src/validate.py` | Starter data checks (Assignment 1: rebuild with Great Expectations) |
| `src/prepare.py` | Stratified train/test split into `data/processed/` |
| `src/train.py` | Baseline classifier (Assignment 1: add MLflow logging) |
| `params.yaml` | Parameters used by `prepare` and `train` |
| `.devcontainer/` | Codespaces configuration (Python 3.12) |

The dataset is **not** committed to Git on purpose: in Assignment 1 you will version it with DVC (`dvc add data/raw/ai4i2020.csv`).
More starter files (Docker, monitoring stack, sample maintenance documents) will be added later in the week, before the sessions that need them.

## Assignment 1 solution

Versioned, validated data and a logged baseline, verified with Python 3.12.8.
The accompanying Git bundle preserves the tested commit and the original
program template history. To use it, run
`git clone stc-mlops-a1.bundle stc-mlops-a1` beside the bundle.

If you are publishing this checkout, create an empty GitHub repository
under your account, without an initial README, then update the clone's
`origin` and push `main`. This preserves the commit shown in the report.
If you already generated a GitHub repository with **Use this template**,
apply the Assignment 1 commit there instead and update the report with the
new commit hash.

### Reproduce

Run in a Python 3.12 environment from the repository root. In Windows, use
Git Bash or activate the environment with the appropriate shell command.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/get_data.py
dvc add data/raw/ai4i2020.csv
dvc push data/raw/ai4i2020.csv.dvc
dvc dag
dvc repro
python src/demo_corruption.py
dvc metrics show
cat data/processed/class_balance.json
```

The existing Git checkout is already DVC-initialized. The default remote
named `local` resolves to `.dvc-storage/` in the checkout and is created by
the first push. The public UCI download bootstraps the identical input in a
fresh checkout whose local remote has no cache yet. The raw input is
tracked by DVC and excluded from Git.

If generated outputs are absent and you want an additional MLflow run, use
`dvc repro --force train`. The initial run in a fresh checkout executes the
stages when the DVC cache and generated outputs are absent.

### Inspect the MLflow run

From the same directory, after reproduction:

```bash
mlflow ui --backend-store-uri sqlite:///tracking/mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select experiment
`STC-A1-AnmolTyagi-S24CSEU0634`. The current run ID is in
`outputs/run.json`. The artifact tab contains `confusion_matrix.png`.
The DVC data tag is read from the raw dependency in the validate stage of
`dvc.lock` and checked against the validated CSV.

## Dataset credit

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", Third International Conference on Artificial Intelligence for Industries (AI4I), 2020.
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licensed under CC BY 4.0.

## Contact

Program Coordinators: Dr. Gaurav Tripathi (Bennett University) and Dr. Vishal Krishna Singh (University of Essex, UK).
Questions during the program: the program WhatsApp group or the daily Q&A hour.

## Assignment 2 · Tuning, registry, and CI

Install the Assignment 2 tools in Python 3.11 with
`python -m pip install -r requirements-a2.txt`. In separate terminals, run
these servers from the repository root:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000 --workers 1
prefect server start --host 127.0.0.1 --port 4200
```

Then run the flow with both servers reachable:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export PREFECT_API_URL=http://127.0.0.1:4200/api
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m src.assignment2_flow
```

In PowerShell use `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"`
and `$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"`.
The original `dvc repro` still runs the Assignment 1 baseline.
`python -m src.train --tune` runs only the tracked search after the DVC
prepare stage. The flow also promotes the selected model to
`models:/ai4i-clf@champion` and scores the first five held-out rows.

To run the CI checks locally:

```bash
python scripts/get_data.py
dvc repro --force prepare
ruff check src scripts tests
python -m pytest -v
```

Model selection uses a validation split within the training set. The designated
DVC test set is held back until the winner and its threshold are fixed. The test
suite reproduces the same seeded selection without either local server. The
0.55 recall floor is a regression guard against the Assignment 1 recall of
approximately 0.565. It is not an industrial release target.

## Assignment 3 · Containerised API and canary

From the repository root on a Linux machine with Docker and Chrome, install
`requirements-a3.txt` and run `bash scripts/assignment3_run.sh`. The script
builds `ai4i-api:0.1`, starts MLflow on loopback, recreates the Assignment 2
champion, registers a shallower challenger and collects evidence under
`outputs/assignment3/`. The GitHub Actions workflow runs the same recipe.

`GET /health` reports readiness and loaded registry versions. `POST /predict`
accepts only the six Day 1 measurement fields, including product Type.
Both registry models are loaded at startup when `CANARY_WEIGHT` is positive.
A value of `0.10` sends each valid request independently to the challenger
with probability 0.10. Redeploy or restart with `CANARY_WEIGHT=0` to direct
all traffic to the champion. Both the response and the audit log identify
the alias, exact model version and request ID.

## Assignment 4 · Monitoring and edge inference

On Linux with Docker Compose and Chrome, install `requirements-a4.txt` and run
`bash scripts/assignment4_run.sh`. This repository provisions Prometheus and Grafana
via `docker-compose.yml`, captures replay-window dashboards, and benchmarks an
MLP and two ONNX exports inside a one-CPU, 512 MiB container. Reports and
measurements are written to `outputs/assignment4/`. The Assignment 4 workflow
uploads that directory as an artifact.

The Day 1 API contract stays active during replay. Requests rejected by the
contract appear in the dashboard as HTTP 422. Evidently processes the raw
pre-validation window so rejected measurements still contribute to drift
detection. Its trigger requests review before retraining. The model benchmark
uses the same eight encoded inputs (five measurements and three Type indicators)
and the same validation-selected decision threshold for all three models.
