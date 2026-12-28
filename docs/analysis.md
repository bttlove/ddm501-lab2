# Experiment Report: Movie Rating Prediction

## 1. Setup

- Data: MovieLens 100K (100,000 ratings, 943 users, 1,682 movies, scale 1-5).
- Split: 80% train (80,000) / 20% test (20,000), seed 42. SVD and NMF use `random_state=42`.
- 9 configurations across three families: SVD (4), NMF (2), user-based KNN (3).
- Metrics: RMSE (selection metric, penalises large errors), MAE, coverage, training time.
- Tracking: MLflow experiment `hyperparameter-tuning`; each run stores parameters,
  metrics, the model (pickle and MLflow pyfunc) and two diagnostic plots.

## 2. Results

| Rank | Model | Parameters | Test RMSE | Test MAE | CV RMSE (5-fold) | Train RMSE (CV) | Coverage % | Train s |
|---|---|---|---|---|---|---|---|---|
| 1 | SVD | factors=50, epochs=20, lr=0.005 | 0.9348 | 0.7377 | 0.9338 ± 0.0038 | 0.775 | 100.00 | 0.31 |
| 2 | SVD | factors=100, epochs=20, lr=0.005 | 0.9352 | 0.7375 | 0.9350 ± 0.0036 | 0.683 | 100.00 | 0.46 |
| 3 | SVD | factors=150, epochs=30, lr=0.01 | 0.9596 | 0.7535 | 0.9599 ± 0.0044 | 0.246 | 100.00 | 0.94 |
| 4 | SVD | factors=100, epochs=50, lr=0.005 | 0.9667 | 0.7583 | 0.9648 ± 0.0046 | 0.354 | 100.00 | 1.13 |
| 5 | KNN | k=40, pearson | 1.0150 | 0.8037 | 1.0120 ± 0.0044 | 0.756 | 99.71 | 0.22 |
| 6 | KNN | k=40, cosine | 1.0194 | 0.8038 | 1.0171 ± 0.0047 | 0.896 | 99.82 | 0.17 |
| 7 | KNN | k=20, cosine | 1.0284 | 0.8099 | 1.0252 ± 0.0037 | 0.848 | 99.82 | 0.17 |
| 8 | NMF | factors=50, epochs=50 | 1.0294 | 0.7851 | 1.0313 ± 0.0047 | 0.831 | 99.82 | 1.11 |
| 9 | NMF | factors=100, epochs=50 | 1.1017 | 0.8394 | 1.1020 ± 0.0047 | 0.923 | 99.82 | 2.13 |

SVD regularisation is 0.02 in all SVD runs. Training times come from one small
machine and only indicate relative cost.

![Test error by experiment](experiment_comparison.png)

## 3. Analysis

**SVD is the strongest family.** Its worst configuration (RMSE 0.967) still beats
the best KNN (1.015) and the best NMF (1.029).

**More training hurts.** With 100 factors, going from 20 to 50 epochs raises CV
RMSE from 0.935 to 0.965 while train RMSE falls from 0.683 to 0.354. This is
overfitting. The 150-factor run shows the same pattern (train RMSE 0.246), but it
changes factors, epochs and learning rate together, so its result cannot be
attributed to any one of them.

**50 and 100 factors are effectively tied** at 20 epochs. The gap (0.9338 vs
0.9350 in CV) is smaller than the fold-to-fold standard deviation. The 50-factor
model is preferred because it is smaller and trains faster.

**NMF.** Doubling the factors from 50 to 100 makes it clearly worse (1.031 to
1.102 CV RMSE). Regularisation was left at the library default and not tuned.

**KNN.** k=40 is slightly better than k=20, and Pearson slightly better than cosine.
It trains fastest, but has the higher error and cannot make a neighbourhood
prediction for a small share of pairs (coverage below 100%).

## 4. Recommendation

Use **SVD (50 factors, 20 epochs, lr 0.005, reg 0.02)**. It has the lowest test and
cross-validated RMSE, full coverage and low training cost.

**Current registry state.** In the Docker Compose run shown in the screenshots,
the DAG ran first and registered versions 1 and 2 (100 factors, as set in the lab
specification). The sweep then registered this 50-factor model as version 3, which
is now in Production; versions 1 and 2 are Archived. A later DAG run would register
a new version from the `movie-rating-prediction` experiment and move it to
Production. The two configurations are tied within fold-to-fold variation.

## 5. Limitations and Next Steps

- Ranking and selection use the test split. Cross-validation agrees on the top two,
  but a separate validation split would give an unbiased final score.
- The grid is small: regularisation was not varied for SVD or NMF.
- The split is random, not by time, so it does not measure performance on future ratings.
- Next: tune `reg_all`, `n_factors` below 50, and early stopping on a validation set.

## 6. Screenshots

### MLflow: experiment runs, sorted by RMSE
![Runs](screenshots/mlflow_experiments.png)

### MLflow: run comparison (parameters and metrics)
![Compare](screenshots/mlflow_compare.png)

### MLflow: best run and artifacts
![Best run](screenshots/mlflow_best_run.png)
![Plots](screenshots/mlflow_artifacts.png)

### MLflow: model registry
![Registry](screenshots/mlflow_model_registry.png)

### Airflow: DAG runs
![DAG](screenshots/airflow_dag.png)

All screenshots, MLflow and Airflow, come from the Docker Compose stack (MLflow 2.9.2,
Airflow 2.8.0 with LocalExecutor and PostgreSQL). `experiment_report.md` was generated
by an earlier run of the same sweep (09:54, best run `0f9be5d3...`), and the screenshots
show the Docker run (10:49, best run `a23e7939...`). RMSE and MAE are the same in both
because seeds are fixed; run IDs and training times differ.
