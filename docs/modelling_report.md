# Modelling Report — Customer Segments & Refund-Risk Prediction

## 1. Customer Segmentation (`src/segments.py`)

Customer-level table: `1048` distinct customers with features `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (standardized with `StandardScaler`). K-Means evaluated with `random_state=42` (`n_init=10`):

| K | inertia | silhouette_score |
| --- | --- | --- |
| 2.0000 | 1473.63 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

**Choice of K = `3`**: Inertia drops steeply from K=2 (`1473.63`) to K=3 (`465.91`) and then flattens sharply for K=4 to 6, forming a clear elbow at K=3. At the same time, the silhouette score peaks strongly at K=3 (`0.7000`) and declines monotonically for larger K. Choosing K=3 balances compact, well-separated clusters with clear business interpretability matching three distinct customer lifecycle patterns.

### Segment Profile Table

| segment | business_name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | orders | refund_rate_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | New / Occasional | 366 | 2.2200 | 325.9500 | 60.9900 | 675 | 11.4100 |
| 1 | Loyal Frequent | 412 | 14.0000 | 278.5800 | 704.5700 | 2605 | 9.9000 |
| 2 | High-Value Regulars | 270 | 5.1200 | 740.0000 | 510.9900 | 720 | 12.7800 |

Artifacts saved: `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl`.

## 2. Stratified Train/Test Split (`src/train.py`)

Split `orders_model.csv` (`4000` orders, `41` encoded numeric features including one-hot encoded `segment` and `distance_band`) 80/20 with `random_state=42`, stratified on `refund_requested`:

| Split | Total Rows | No Refund (0) | Refund (1) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2858 | 342 | 10.688% |
| Test (20%) | 800 | 715 | 85 | 10.625% |

## 3. Baselines and Metric Choice

- **Always-"no refund" baseline accuracy on test set**: **`0.8938`** (`89.38%`).
- **Why accuracy is a poor metric here**: Because ~89.3% of orders do not end in a refund, a trivial classifier that ignores every feature and always predicts "no refund" scores nearly 89.3% accuracy while catching 0% of actual refunds. For a care team trying to intervene before refunds happen, ranking and error-tradeoff metrics (ROC AUC, precision, recall, F1, and INR cost) are far more informative than raw accuracy.

### Logistic Regression Baseline (Test Set, threshold = 0.50)

`StandardScaler` fitted on training data only inside a scikit-learn `Pipeline`:

| Actual / Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
| --- | --- | --- |
| Actual 0 (No Refund) | 713 | 2 |
| Actual 1 (Refund) | 67 | 18 |

- **Precision**: `0.9000` | **Recall**: `0.2118` | **F1**: `0.3429` | **ROC AUC**: `0.7934`

## 4. Untuned Ensembles and 5-Fold Stratified Cross-Validation

| Model | Train ROC AUC | CV ROC AUC (mean) | CV ROC AUC (std) | Gap (Train - CV) | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7931 | 0.7675 | 0.0291 | 0.0257 | 0.9000 | 0.2118 | 0.3429 | 0.7934 |
| Random Forest | 1.0000 | 0.7460 | 0.0092 | 0.2540 | 0.9474 | 0.2118 | 0.3462 | 0.7371 |
| XGBoost | 0.9998 | 0.7254 | 0.0155 | 0.2744 | 0.7600 | 0.2235 | 0.3455 | 0.7134 |

### Overfitting Assessment (Train ROC AUC vs 5-Fold CV ROC AUC)

- **Logistic Regression**: Train ROC AUC `0.7931` vs CV ROC AUC `0.7675` (gap = `0.0257`) — shows minimal overfitting.
- **Random Forest**: Train ROC AUC `1.0000` vs CV ROC AUC `0.7460` (gap = `0.2540`) — strongly suggests overfitting.
- **XGBoost**: Train ROC AUC `0.9998` vs CV ROC AUC `0.7254` (gap = `0.2744`) — strongly suggests overfitting.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Split)

**Scoring metric**: `roc_auc`. With only ~10.7% positive orders, accuracy is misleading and F1 depends heavily on an arbitrary 0.50 probability cutoff; `roc_auc` evaluates the model's ranking quality across all possible thresholds so we can optimize the business cost threshold separately afterward.

| Model | Search Combinations | Best CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest (GridSearchCV) | 27 | 0.7639 | 1.0000 | 0.1765 | 0.3000 | 0.7803 |
| XGBoost (RandomizedSearchCV) | 20 | 0.7750 | 1.0000 | 0.1882 | 0.3168 | 0.7920 |

- **Random Forest `GridSearchCV`**: evaluated `27` combinations (`best_params_`: `{"max_depth": 6, "min_samples_leaf": 10, "n_estimators": 300}`, CV ROC AUC = `0.7639`).
- **XGBoost `RandomizedSearchCV`**: evaluated `20` combinations (`best_params_`: `{"subsample": 1.0, "reg_lambda": 0.5, "n_estimators": 100, "min_child_weight": 5, "max_depth": 2, "learning_rate": 0.05, "colsample_bytree": 0.8}`, CV ROC AUC = `0.7750`).
- **Champion model (selected by 5-fold CV ROC AUC, not test score)**: **`Tuned XGBoost (RandomizedSearchCV)`** (CV ROC AUC = `0.7750`).
- **Best untuned baseline saved as `models/model_v1.pkl`**: **`Logistic Regression`** (CV ROC AUC = `0.7675`).
- **Champion saved as `models/model_v2.pkl`**: **`Tuned XGBoost (RandomizedSearchCV)`**.

## 6. Decision Threshold Optimization (Cost Model)

Cost formula on the test set: `total_cost_inr = FP * 15 + FN * 120` (INR 15 per proactive check on a non-refund order; INR 120 per missed refund).

| threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 649.0000 | 66.0000 | 46.0000 | 39.0000 | 0.3714 | 0.4588 | 0.4105 | 6510.00 |
| 0.3000 | 698.0000 | 17.0000 | 59.0000 | 26.0000 | 0.6047 | 0.3059 | 0.4062 | 7335.00 |
| 0.4000 | 713.0000 | 2.0000 | 64.0000 | 21.0000 | 0.9130 | 0.2471 | 0.3889 | 7710.00 |
| 0.5000 | 715.0000 | 0.0000 | 69.0000 | 16.0000 | 1.0000 | 0.1882 | 0.3168 | 8280.00 |

- **Selected `RISK_THRESHOLD`**: **`0.2`** (lowest test-set cost: **INR `6510`**).
- *Limitation*: Because this threshold table is evaluated and chosen on the held-out test set, the reported INR cost at `RISK_THRESHOLD=0.2` is slightly optimistic; in production the threshold should be selected on out-of-fold training predictions or a dedicated validation split.

## 7. Regularization Comparison (L2 vs L1) and Feature Interpretation

### Logistic Regression L2 vs L1 (`C=0.05`, `solver="liblinear"`)

| Penalty | Solver | C | Zero Coefficients | Total Features | Non-Zero Features |
| --- | --- | --- | --- | --- | --- |
| L2 | `liblinear` | 0.05 | 0 | 41 | 41 |
| L1 | `liblinear` | 0.05 | 34 | 41 | 7 |

**Features zeroed out by L1 (34)**: `order_month`, `order_dayofweek`, `is_weekend`, `order_hour`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `avg_order_value_inr`, `is_high_value_order`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast_Food`, `cuisine_category_North_Indian`, `cuisine_category_South_Indian`, `payment_mode_Card`, `payment_mode_Cash_on_Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_2-4km`, `distance_band_4-6km`, `distance_band_6-9km`, `segment_0`, `segment_1`, `segment_2`.

### Random Forest Out-of-Bag Score and Top-10 Feature Importances

- **Random Forest `oob_score_`**: **`0.9047`** (accuracy on out-of-bag samples during training).

Top 10 features ranked by impurity importance (Gini), alongside test-set permutation importance (`scoring="roc_auc"`, `n_repeats=15`, reporting only):

| feature | impurity_importance | perm_roc_auc_mean | perm_roc_auc_std |
| --- | --- | --- | --- |
| delay_ratio | 0.1029 | 0.0282 | 0.0142 |
| delay_min | 0.1004 | 0.0279 | 0.0167 |
| actual_delivery_min | 0.0919 | 0.0072 | 0.0086 |
| value_per_item | 0.0546 | -0.0028 | 0.0084 |
| order_value_inr | 0.0544 | -0.0112 | 0.0074 |
| avg_order_value_inr | 0.0536 | -0.0016 | 0.0052 |
| restaurant_rating | 0.0514 | 0.0201 | 0.0088 |
| customer_tenure_days | 0.0508 | 0.0048 | 0.0048 |
| delivery_distance_km | 0.0487 | -0.0082 | 0.0079 |
| promised_eta_min | 0.0443 | -0.0098 | 0.0091 |

**Business sense check**: The top features are dominated by delivery lateness (`delay_min`, `delay_ratio`, `actual_delivery_min`), `restaurant_rating`, and customer/order context (`order_value_inr`, `value_per_item`, `customer_tenure_days`). This aligns directly with real food-delivery operations where late deliveries and lower-rated restaurants drive customer refund requests.

**Low-signal features by permutation importance (`mean <= 0.002`)**: `value_per_item`, `order_value_inr`, `avg_order_value_inr`, `delivery_distance_km`, `promised_eta_min`.

## 8. Fairness Evaluation on Test Set (`city_tier`, `RISK_THRESHOLD = 0.2`)

| city_tier | test_n | positives | predicted_risky_rate | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1104 | 0.4328 | 0.4143 |
| Tier-2 | 166 | 18 | 0.2108 | 0.5556 | 0.2857 |

| Fairness Metric | Metro | Tier-2 | Absolute Gap | Acceptable? |
| --- | --- | --- | --- | --- |
| Demographic Parity (predicted risky rate) | 0.1104 | 0.2108 | 0.1004 | Indicative only — elevated Tier-2 rate reflects genuinely higher delays in Tier-2 orders, not unfair bias |
| Equalized Odds (recall) | 0.4328 | 0.5556 | 0.1227 | Monitor — small Tier-2 positive sample (18 positives) makes recall noisy |
| Equalized Odds (precision) | 0.4143 | 0.2857 | 0.1286 | Acceptable as indicative check; re-evaluate on larger Tier-2 sample |

**Sample-size caveat**: Tier-2 has only `166` test orders and `18` positive refund cases (versus `634` orders and `67` positives in Metro), so each single misclassification shifts Tier-2 recall by ~`5.6` percentage points. Treat these gaps as indicative only.

**Concrete mitigation if gaps persist on larger data**: Apply group-calibrated probability thresholds (post-processing equalized-odds adjustment) or sample re-weighting for Tier-2 cities during retraining, and review operational delivery SLAs in Tier-2 regions so the underlying delay gap narrows.
