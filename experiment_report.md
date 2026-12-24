# Experiment Results

Generated: 2026-12-24 09:54:32

## Summary

- Total experiments: 9
- Successful: 9
- Failed: 0

## Results (sorted by RMSE, lower is better)

| Rank | Model | Parameters | RMSE | MAE |
|------|-------|------------|------|-----|
| 1 | svd | n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9348 | 0.7377 |
| 2 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9352 | 0.7375 |
| 3 | svd | n_factors=150, n_epochs=30, lr_all=0.01, reg_all=0.02 | 0.9596 | 0.7535 |
| 4 | svd | n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.02 | 0.9667 | 0.7583 |
| 5 | knn | k=40, sim_options=pearson | 1.0150 | 0.8037 |
| 6 | knn | k=40, sim_options=cosine | 1.0194 | 0.8038 |
| 7 | knn | k=20, sim_options=cosine | 1.0284 | 0.8099 |
| 8 | nmf | n_factors=50, n_epochs=50 | 1.0294 | 0.7851 |
| 9 | nmf | n_factors=100, n_epochs=50 | 1.1017 | 0.8394 |

## Best Model

- Model: svd
- Parameters: n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02
- RMSE: 0.9348
- MAE: 0.7377
- Run ID: 0f9be5d314734d14aa4f4244523a1288
