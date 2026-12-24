"""
Model Training Stage for ML Pipeline.

This module handles:
- Model initialization
- Model training
- MLflow experiment tracking

"""

import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import mlflow
import mlflow.pyfunc
from surprise import SVD, NMF, KNNBasic

from pipeline.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_CONFIGS,
    MODELS_DIR,
    RANDOM_STATE,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Model Classes Registry
# =============================================================================
MODEL_CLASSES = {
    "svd": SVD,
    "nmf": NMF,
    "knn": KNNBasic,
}


class SurpriseModelWrapper(mlflow.pyfunc.PythonModel):
    """Expose a pickled Surprise model through the MLflow pyfunc interface."""

    def load_context(self, context):
        with open(context.artifacts["model_file"], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input):
        """model_input: DataFrame with string columns user_id and movie_id."""
        return [
            self.model.predict(str(u), str(i)).est
            for u, i in zip(model_input["user_id"], model_input["movie_id"])
        ]


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> None:
    """
    Setup MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow configured: URI={tracking_uri}, Experiment={experiment_name}")


# =============================================================================
# train_model function
# =============================================================================
def train_model(
    trainset: Any,
    model_type: str = "svd",
    run_name: Optional[str] = None,
    **model_params
) -> Tuple[Any, str]:
    """
    Train a recommendation model and log to MLflow.
    
    Steps:
    
    1. Start an MLflow run (with optional run_name)
    2. Log all model parameters to MLflow:
       - model_type
       - All hyperparameters from model_params
    3. Initialize the model using MODEL_CLASSES[model_type]
    4. Train the model using model.fit(trainset)
    5. Save the model to a pickle file
    6. Log the model file as an MLflow artifact
    7. Return the trained model and the run_id
    
    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn')
        run_name: Optional name for the MLflow run
        **model_params: Model hyperparameters
        
    Returns:
        Tuple of (trained_model, run_id)
        
    Example:
        model, run_id = train_model(
            trainset, 
            model_type='svd',
            n_factors=100,
            n_epochs=20
        )
    """

    model_class = get_model_class(model_type)
    # Fixed seed so that SVD/NMF runs are reproducible
    if model_type in ("svd", "nmf"):
        model_params.setdefault("random_state", RANDOM_STATE)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_type", model_type)
        for key, value in model_params.items():
            mlflow.log_param(key, value)
        mlflow.log_param("train_n_ratings", trainset.n_ratings)

        model = model_class(**model_params)
        logger.info(f"Training {model_type} model...")
        start = time.time()
        model.fit(trainset)
        mlflow.log_metric("train_seconds", time.time() - start)

        # Plain pickle for the Lab 1 API
        model_path = MODELS_DIR / f"model_{model_type}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        mlflow.log_artifact(str(model_path))

        # MLflow model format, required by the Model Registry
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=SurpriseModelWrapper(),
            artifacts={"model_file": str(model_path)},
        )

        run_id = run.info.run_id

    logger.info(f"Training complete. Run ID: {run_id}")
    return model, run_id


# =============================================================================
# train_with_config function
# =============================================================================
def train_with_config(trainset: Any, config: Dict[str, Any]) -> Tuple[Any, str]:
    """
    Train model using a configuration dictionary.
    
    Steps:
    1. Extracts model_type from config
    2. Passes remaining config items as model_params
    3. Calls train_model() with the extracted parameters
    
    Args:
        trainset: Surprise trainset object
        config: Configuration dictionary with model_type and hyperparameters
        
    Returns:
        Tuple of (trained_model, run_id)
        
    Example:
        config = {"model_type": "svd", "n_factors": 100, "n_epochs": 20}
        model, run_id = train_with_config(trainset, config)
    """

    params = config.copy()
    model_type = params.pop("model_type")
    return train_model(trainset, model_type=model_type, **params)


# =============================================================================
# get_model_class function
# =============================================================================
def get_model_class(model_type: str):
    """
    Get the model class for a given model type.
    
    Steps:
    1. Validates model_type is in MODEL_CLASSES
    2. Returns the corresponding class
    3. Raises ValueError for invalid model types
    
    Args:
        model_type: Type of model ('svd', 'nmf', 'knn')
        
    Returns:
        Model class from Surprise library
        
    Raises:
        ValueError: If model_type is not supported
    """

    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: {list(MODEL_CLASSES)}"
        )
    return MODEL_CLASSES[model_type]


# =============================================================================
# Helper functions (PROVIDED)
# =============================================================================
def get_default_params(model_type: str) -> Dict[str, Any]:
    """
    Get default parameters for a model type.
    
    Args:
        model_type: Type of model
        
    Returns:
        Dictionary of default parameters
    """
    return MODEL_CONFIGS.get(model_type, {})


def list_available_models() -> list:
    """
    List all available model types.
    
    Returns:
        List of model type names
    """
    return list(MODEL_CLASSES.keys())


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split
    
    print("Testing Training Module")
    print("=" * 50)
    
    # Setup MLflow
    setup_mlflow()
    
    # Load data
    trainset, testset, _ = load_and_split()
    
    model, run_id = train_model(
        trainset, model_type="svd", run_name="test_run", n_factors=50, n_epochs=10
    )
    print(f"Model trained. Run ID: {run_id}")
