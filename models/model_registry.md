# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.50) | Test F1 (thr=0.20) | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` (train split: 3200 rows) | Logistic Regression | `{"clf__C": 1.0, "clf__solver": "lbfgs"}` | 0.7934 | 0.3429 | - | 2026-12-23 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` (train split: 3200 rows) | Tuned XGBoost (RandomizedSearchCV) | `{"subsample": 1.0, "reg_lambda": 0.5, "n_estimators": 100, "min_child_weight": 5, "max_depth": 2, "learning_rate": 0.05, "colsample_bytree": 0.8}` | 0.7920 | 0.3168 | 0.4105 | 2026-12-23 |

- **Champion selection rule**: highest 5-fold stratified CV ROC AUC on the training split (not test score).
- **Serving threshold (`RISK_THRESHOLD`)**: `0.2` (selected by minimizing INR cost on the test set: FP = INR 15, FN = INR 120).
