"""Point tests at a throwaway MLflow store so they need no running server."""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="mlflow-test-")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_tmp}/mlflow.db"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "tests"
os.chdir(_tmp)  # default ./mlruns artifacts land in the temp directory
