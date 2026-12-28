"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script runs multiple experiments with different configurations
and logs all results to MLflow for comparison.


Usage:
    python -m experiments.run_experiments
"""

import logging
from typing import Dict, Any, List
import json
from datetime import datetime

import mlflow

from pipeline.config import EXPERIMENT_CONFIGS, MLFLOW_EXPERIMENT_NAME
from pipeline.data_ingestion import load_and_split
from pipeline.training import train_model, setup_mlflow
from pipeline.evaluation import evaluate_model
from pipeline.registry import compare_runs, register_best_model

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# run_single_experiment function
# =============================================================================
def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = "hyperparameter-tuning"
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.
    
    Steps:
    1. Sets the MLflow experiment
    2. Extracts model_type from config
    3. Trains the model using train_model()
    4. Evaluates the model using evaluate_model()
    5. Returns experiment results
    
    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment
        
    Returns:
        Dictionary with experiment results:
        {
            'config': dict,
            'run_id': str,
            'metrics': dict
        }
    """

    mlflow.set_experiment(experiment_name)

    params = config.copy()
    model_type = params.pop("model_type")
    parts = []
    for key, value in params.items():
        if isinstance(value, dict):
            parts.append(value.get("name", key))
        else:
            parts.append(f"{key}={value}")

    model, run_id = train_model(
        trainset,
        model_type=model_type,
        run_name="_".join([model_type, *parts]),
        **params,
    )
    metrics = evaluate_model(model, testset, run_id)
    return {"config": config, "run_id": run_id, "metrics": metrics}


# =============================================================================
# run_all_experiments function
# =============================================================================
def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = "hyperparameter-tuning"
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs.
    
    Steps:
    1. Loads data once (for efficiency)
    2. Iterates through all configs
    3. Runs each experiment using run_single_experiment()
    4. Collects and returns all results
    
    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment
        
    Returns:
        List of experiment results
    """

    logger.info(f"Running {len(configs)} experiments...")
    trainset, testset, _ = load_and_split()

    results = []
    for i, config in enumerate(configs, 1):
        logger.info(f"Experiment {i}/{len(configs)}: {config}")
        try:
            results.append(
                run_single_experiment(trainset, testset, config, experiment_name)
            )
        except Exception as e:  # one bad config must not stop the sweep
            logger.error(f"Experiment failed: {e}")
            results.append({"config": config, "error": str(e)})
    return results


# =============================================================================
# generate_experiment_report function
# =============================================================================
def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: str = "experiment_report.md"
) -> str:
    """
    Generate a markdown report from experiment results.
    
    Steps: creates a markdown report with:
    1. Summary statistics
    2. Table of all experiments with metrics
    3. Best performing model details

    The analysis and recommendation are written by hand in docs/analysis.md.
    
    Args:
        results: List of experiment results
        output_path: Path to save the report
        
    Returns:
        Report content as string
    """

    successful = sorted(
        (r for r in results if "metrics" in r), key=lambda r: r["metrics"]["rmse"]
    )

    def describe(config):
        return ", ".join(
            f"{k}={v['name'] if isinstance(v, dict) else v}"
            for k, v in config.items()
            if k != "model_type"
        )

    report = [
        "# Experiment Results",
        f"\nGenerated: {datetime.now():%Y-%m-%d %H:%M:%S}\n",
        "## Summary\n",
        f"- Total experiments: {len(results)}",
        f"- Successful: {len(successful)}",
        f"- Failed: {len(results) - len(successful)}\n",
        "## Results (sorted by RMSE, lower is better)\n",
        "| Rank | Model | Parameters | RMSE | MAE |",
        "|------|-------|------------|------|-----|",
    ]
    for rank, r in enumerate(successful, 1):
        report.append(
            f"| {rank} | {r['config']['model_type']} | {describe(r['config'])} "
            f"| {r['metrics']['rmse']:.4f} | {r['metrics']['mae']:.4f} |"
        )

    if successful:
        best = successful[0]
        report += [
            "\n## Best Model\n",
            f"- Model: {best['config']['model_type']}",
            f"- Parameters: {describe(best['config'])}",
            f"- RMSE: {best['metrics']['rmse']:.4f}",
            f"- MAE: {best['metrics']['mae']:.4f}",
            f"- Run ID: {best['run_id']}",
        ]

    failed = [r for r in results if "error" in r]
    if failed:
        report.append("\n## Failed Experiments\n")
        report += [f"- {r['config']}: {r['error']}" for r in failed]

    content = "\n".join(report) + "\n"
    with open(output_path, "w") as f:
        f.write(content)
    return content


# =============================================================================
# Main Execution
# =============================================================================
def main():
    """Run all experiments and generate report."""
    
    logger.info("=" * 60)
    logger.info("Starting Experiment Runner")
    logger.info("=" * 60)
    
    # Setup MLflow
    setup_mlflow()
    
    # Run experiments
    results = run_all_experiments(
        configs=EXPERIMENT_CONFIGS,
        experiment_name="hyperparameter-tuning"
    )
    
    # Generate report
    report = generate_experiment_report(results, "experiment_report.md")
    
    # Register the best run of this sweep
    if successful_runs := [r for r in results if "metrics" in r]:
        logger.info(f"Registered: {register_best_model('hyperparameter-tuning')}")
    else:
        raise RuntimeError("All experiments failed")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Experiment Summary")
    logger.info("=" * 60)
    
    successful = [r for r in results if 'metrics' in r]
    if successful:
        best = min(successful, key=lambda x: x['metrics'].get('rmse', float('inf')))
        logger.info(f"Total experiments: {len(results)}")
        logger.info(f"Successful: {len(successful)}")
        logger.info(f"Best RMSE: {best['metrics']['rmse']:.4f}")
        logger.info(f"Best config: {best['config']}")
    
    # Compare top runs
    logger.info("\nTop 5 runs:")
    top_runs = compare_runs(
        experiment_name="hyperparameter-tuning", metric="rmse", top_n=5
    )
    for i, run in enumerate(top_runs, 1):
        logger.info(f"  {i}. RMSE={run['metrics'].get('rmse', 'N/A'):.4f} - {run['params']}")
    
    logger.info(f"\nReport saved to: experiment_report.md")
    logger.info("View experiments in MLflow UI: http://localhost:5000")
    
    return results


if __name__ == "__main__":
    main()
