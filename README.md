# Lab 2: ML Pipeline & Experiment Tracking

Course: DDM501

## Overview

Build reproducible ML pipelines with MLflow experiment tracking and Airflow workflow orchestration for the movie rating prediction system.


## Team

- Lê Trung Dũng
- Lâm Quốc Đạt
- Hoàng Phi Hải
- Bùi Tiến Thịnh

## Results

Best model: SVD (50 factors, 20 epochs), test RMSE 0.9348, MAE 0.7377.
Full analysis and screenshots: [docs/analysis.md](docs/analysis.md).

## Project Structure

```
pipeline/        config, data_ingestion, preprocessing, training, evaluation, registry, run_pipeline
experiments/     run_experiments.py (9 configurations: SVD, NMF, KNN)
dags/            ml_training_dag.py (weekly training DAG)
tests/           pytest suite (uses a temporary MLflow store)
docker/          airflow.Dockerfile
docker-compose.yml
docs/            experiment analysis, chart, screenshots
scripts/         setup_mlflow.py, analyze_experiments.py
```

## Setup (Python 3.10 or 3.11)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install "setuptools<70" "cython<3.1" "numpy==1.26.2" joblib
pip install -r requirements.txt
```

scikit-surprise is compiled from source, so a C++ compiler is required
(Xcode Command Line Tools, build-essential, or Microsoft C++ Build Tools).
MovieLens 100K is downloaded automatically on first use.

If the download fails on Windows with `CERTIFICATE_VERIFY_FAILED`, point Python at the
`certifi` certificates and run the command again. Do not turn certificate checking off.

```powershell
$env:SSL_CERT_FILE = python -m certifi
```

## Run Locally

Terminal 1, MLflow server:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --serve-artifacts \
  --artifacts-destination ./mlartifacts --port 5000
```

Terminal 2:

```bash
python -m pipeline.run_pipeline                 # one end-to-end run
python -m pipeline.run_pipeline --register      # and register the best run
python -m experiments.run_experiments           # sweep, experiment_report.md, register best
python -m scripts.analyze_experiments           # chart and cross-validation
pytest
```

MLflow UI: http://localhost:5000. On macOS, AirPlay Receiver may occupy port 5000;
turn it off or use another port and set `MLFLOW_TRACKING_URI`.

## Run with Docker (MLflow + Airflow)

```bash
mkdir -p logs data
echo "AIRFLOW_UID=$(id -u)" > .env     # Linux only
docker compose up -d --build
```

Airflow UI: http://localhost:8080 (admin / admin, local use only).
Unpause `movie_rating_training`, then trigger it.

Run the 9 experiments against the same MLflow server (Bash or PowerShell, from the
repository root):

```bash
docker compose run --rm -v "${PWD}:/workspace" -w /workspace airflow-scheduler python -m experiments.run_experiments
```

This overwrites `experiment_report.md` with the new run and registers its best model.

## Pipeline

| Stage | Module | Notes |
|---|---|---|
| Ingestion | `data_ingestion.py` | 80/20 split, fixed seed 42 |
| Validation | `preprocessing.py` | the DAG and `run_pipeline` stop if validation fails |
| Training | `training.py` | logs parameters, training time, pickle and pyfunc model |
| Evaluation | `evaluation.py` | RMSE, MAE, MSE, MAPE, coverage, two plots |
| Registry | `registry.py` | lowest RMSE is registered and moved to Production |

DAG `movie_rating_training` (`@weekly`):
`load_data -> preprocess_data -> train_model -> evaluate_model -> decide_registration
-> register_model | skip_registration -> cleanup`. A model is registered only when
the current run has RMSE < 1.0.

## Known Limitations

- The best model is chosen on the test split, so its reported score is slightly
  optimistic. A separate validation split or cross-validation would fix this.
- `register_model` picks the best run in the whole experiment, not only the run
  that just finished.
- MLflow registry stages are deprecated since MLflow 2.9 (still used here because
  the lab asks for them).
