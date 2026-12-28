"""
Comparison chart and 5-fold cross-validation for the hyperparameter sweep.

Run after the experiments:
    python -m scripts.analyze_experiments
"""

import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import mlflow
from surprise.model_selection import KFold, cross_validate

from pipeline.config import EXPERIMENT_CONFIGS, MLFLOW_TRACKING_URI, RANDOM_STATE
from pipeline.data_ingestion import load_data
from pipeline.training import MODEL_CLASSES

EXPERIMENT_NAME = "hyperparameter-tuning"
CHART_PATH = "docs/experiment_comparison.png"


def get_runs(experiment_name: str = EXPERIMENT_NAME) -> List[Any]:
    """Return the runs of an experiment, lowest RMSE first."""
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(
            f"Experiment '{experiment_name}' not found. "
            "Run python -m experiments.run_experiments first."
        )
    return client.search_runs(
        [experiment.experiment_id], order_by=["metrics.rmse ASC"]
    )


def short_name(run_name: str) -> str:
    """Drop the default SVD settings from a run name to keep labels readable."""
    for old, new in (
        ("_lr_all=0.005", ""),
        ("_reg_all=0.02", ""),
        ("_lr_all=0.01", "_lr=0.01"),
    ):
        run_name = run_name.replace(old, new)
    return run_name


def plot_comparison(runs: List[Any], output_path: str = CHART_PATH) -> None:
    """Save a bar chart of test RMSE and MAE for every run."""
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = range(len(runs))
    for offset, metric in ((-0.2, "rmse"), (0.2, "mae")):
        bars = ax.barh(
            [i + offset for i in positions],
            [run.data.metrics[metric] for run in runs],
            0.4,
            label=metric.upper(),
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    names = [short_name(run.info.run_name) for run in runs]
    ax.set_yticks(list(positions), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_title("Test error by experiment (lower is better)")
    # Outside the axes, so the legend never covers a value
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def cross_validate_all(configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS) -> None:
    """Print 5-fold cross-validated test and train RMSE for every configuration."""
    data = load_data()
    print("\n5-fold CV: config | test rmse mean +/- std | train rmse")
    for config in configs:
        params = dict(config)
        model_type = params.pop("model_type")
        if model_type == "knn":
            params["verbose"] = False
        else:
            params["random_state"] = RANDOM_STATE

        scores = cross_validate(
            MODEL_CLASSES[model_type](**params),
            data,
            measures=["rmse"],
            cv=KFold(5, random_state=RANDOM_STATE),
            return_train_measures=True,
        )
        test_rmse = scores["test_rmse"]
        print(
            f"{config} | {test_rmse.mean():.4f} +/- {test_rmse.std():.4f} "
            f"| {scores['train_rmse'].mean():.4f}",
            flush=True,
        )


def main() -> None:
    """Print the logged metrics, save the chart, then run cross-validation."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    runs = get_runs()
    for run in runs:
        metrics = run.data.metrics
        values = " ".join(
            f"{key}={metrics[key]:.4f}"
            for key in ("rmse", "mae", "coverage", "train_seconds")
        )
        print(run.info.run_name, values)

    plot_comparison(runs)
    print(f"Chart saved to {CHART_PATH}")
    cross_validate_all()


if __name__ == "__main__":
    main()
