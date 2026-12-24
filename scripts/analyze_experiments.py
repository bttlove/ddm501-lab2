"""Comparison chart and 5-fold cross-validation for the sweep.

Run after run_experiments: python -m scripts.analyze_experiments
"""
import os

import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from surprise.model_selection import cross_validate, KFold
from pipeline.config import EXPERIMENT_CONFIGS
from pipeline.data_ingestion import load_data
from pipeline.training import MODEL_CLASSES

from pipeline.config import MLFLOW_TRACKING_URI

os.makedirs("docs", exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = mlflow.MlflowClient()
runs = client.search_runs([client.get_experiment_by_name("hyperparameter-tuning").experiment_id], order_by=["metrics.rmse ASC"])
for r in runs:
    m = r.data.metrics
    print(r.info.run_name, *(f"{k}={m[k]:.4f}" for k in ("rmse","mae","coverage","train_seconds")))
fig, ax = plt.subplots(figsize=(10,5))
names = [r.info.run_name.replace("_lr_all=0.005","").replace("_reg_all=0.02","").replace("_lr_all=0.01","_lr=0.01") for r in runs]
y = range(len(runs))
for off, key in ((-0.2,"rmse"),(0.2,"mae")):
    bars = ax.barh([i+off for i in y], [r.data.metrics[key] for r in runs], 0.4, label=key.upper())
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
ax.set_yticks(list(y), names, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0,1.25); ax.legend(loc="lower right")
ax.set_title("Test error by experiment (lower is better)"); plt.tight_layout(); plt.savefig("docs/experiment_comparison.png", dpi=150)

data = load_data()
print("\n5-fold CV: config | test rmse mean ± std | train rmse")
for c in EXPERIMENT_CONFIGS:
    p = dict(c); t = p.pop("model_type")
    if t != "knn": p["random_state"] = 42
    else: p["verbose"] = False
    res = cross_validate(MODEL_CLASSES[t](**p), data, measures=["rmse"], cv=KFold(5, random_state=42), return_train_measures=True)
    print(t, {k:(v["name"] if isinstance(v,dict) else v) for k,v in c.items() if k!="model_type"}, f"{res['test_rmse'].mean():.4f} ± {res['test_rmse'].std():.4f} | {res['train_rmse'].mean():.4f}")
