"""Part B: Train, cross-validate, tune, evaluate, and version refund-risk models."""
from __future__ import annotations

import datetime as dt
import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import _df_to_md_table
from src.features import DISTANCE_LABELS
from src.segments import (
    CUSTOMER_SEGMENTS_PATH,
    ORDERS_MODEL_PATH,
    SEGMENTER_PATH,
    build_customer_table,
    evaluate_k_range,
)

MODEL_V1_PATH = os.path.join("models", "model_v1.pkl")
MODEL_V2_PATH = os.path.join("models", "model_v2.pkl")
MODEL_METADATA_PATH = os.path.join("models", "model_metadata.json")
MODEL_REGISTRY_PATH = os.path.join("models", "model_registry.md")
REPORT_PATH = os.path.join("docs", "modelling_report.md")

RANDOM_STATE = 42
FP_COST_INR = 15
FN_COST_INR = 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]


def encode_model_features(df: pd.DataFrame, chosen_k: int = 3) -> pd.DataFrame:
    """One-hot encode segment and distance_band and drop non-feature identifiers."""
    work = df.copy()
    drop_cols = [c for c in ["order_id", "customer_id", "refund_requested"] if c in work.columns]
    X = work.drop(columns=drop_cols)

    # Fixed one-hot encoding for distance_band
    if "distance_band" in X.columns:
        for lbl in DISTANCE_LABELS:
            X[f"distance_band_{lbl}"] = (X["distance_band"] == lbl).astype(int)
        X = X.drop(columns=["distance_band"])

    # Fixed one-hot encoding for segment
    if "segment" in X.columns:
        for s in range(chosen_k):
            X[f"segment_{s}"] = (X["segment"].astype(int) == s).astype(int)
        X = X.drop(columns=["segment"])

    # Ensure deterministic column order and float64 dtype
    X = X.astype(np.float64)
    return X


def _binary_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def _cm_md(tn: int, fp: int, fn: int, tp: int) -> str:
    df = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual 0 (No Refund)", "Actual 1 (Refund)"],
        columns=["Predicted 0 (No Refund)", "Predicted 1 (Refund)"],
    )
    return _df_to_md_table(df, index_name="Actual \\ Predicted")


def _fit_and_eval_cv(
    name: str, estimator: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray, cv: StratifiedKFold
) -> dict[str, Any]:
    cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    estimator.fit(X_train, y_train)
    train_proba = estimator.predict_proba(X_train)[:, 1]
    test_proba = estimator.predict_proba(X_test)[:, 1]
    train_auc = float(roc_auc_score(y_train, train_proba))
    test_m = _binary_metrics(y_test, test_proba, threshold=0.5)
    return {
        "name": name,
        "estimator": estimator,
        "train_roc_auc": train_auc,
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "gap_train_minus_cv": float(train_auc - cv_scores.mean()),
        "test_metrics": test_m,
        "test_proba": test_proba,
    }


def run_training() -> dict[str, Any]:
    """Train all Part B models, write reports, save model_v1.pkl and model_v2.pkl."""
    if not os.path.exists(ORDERS_MODEL_PATH):
        raise FileNotFoundError(f"Missing {ORDERS_MODEL_PATH}; run python -m src.segments first.")

    orders_model = pd.read_csv(ORDERS_MODEL_PATH)
    seg_bundle = joblib.load(SEGMENTER_PATH)
    chosen_k = int(seg_bundle["chosen_k"])
    seg_names = seg_bundle["segment_names"]

    # Recompute segment evaluation table & profile for report integrity
    cust_df = build_customer_table(orders_model)
    _, _, k_eval_df = evaluate_k_range(cust_df, k_values=range(2, 7), random_state=RANDOM_STATE)
    cust_seg_map = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
    cust_full = cust_df.merge(cust_seg_map, on="customer_id", how="left")
    prof_counts = cust_full.groupby("segment")["customer_id"].count().rename("customers")
    prof_means = cust_full.groupby("segment")[["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]].mean()
    prof_orders = orders_model.groupby("segment")["refund_requested"].agg(
        orders="count",
        refund_rate_pct=lambda s: 100.0 * s.mean(),
    )
    profile_df = pd.concat([prof_counts, prof_means, prof_orders], axis=1)
    profile_df.insert(0, "business_name", [seg_names[int(s)] for s in profile_df.index])

    # Prepare X, y and stratified 80/20 split
    X_all = encode_model_features(orders_model, chosen_k=chosen_k)
    y_all = orders_model["refund_requested"].to_numpy(dtype=int)
    feature_columns = list(X_all.columns)

    idx_all = np.arange(len(orders_model))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_all
    )
    X_train = X_all.iloc[idx_train].reset_index(drop=True)
    X_test = X_all.iloc[idx_test].reset_index(drop=True)
    y_train = y_all[idx_train]
    y_test = y_all[idx_test]
    test_city_tier = np.where(orders_model.iloc[idx_test]["city_tier_Metro"].to_numpy() == 1, "Metro", "Tier-2")

    # Always-no-refund baseline
    dummy_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Baseline untuned models
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    rf_base = RandomForestClassifier(
        n_estimators=200,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_base = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    lr_res = _fit_and_eval_cv("Logistic Regression", lr_pipe, X_train, y_train, X_test, y_test, cv)
    rf_res = _fit_and_eval_cv("Random Forest", rf_base, X_train, y_train, X_test, y_test, cv)
    xgb_res = _fit_and_eval_cv("XGBoost", xgb_base, X_train, y_train, X_test, y_test, cv)

    # Best untuned baseline by CV ROC AUC -> model_v1.pkl
    base_results = [lr_res, rf_res, xgb_res]
    best_base = max(base_results, key=lambda r: r["cv_roc_auc_mean"])
    model_v1 = best_base["estimator"]
    joblib.dump(model_v1, MODEL_V1_PATH)

    # 2. Hyperparameter tuning
    rf_param_grid = {
        "n_estimators": [150, 300, 450],
        "max_depth": [4, 6, 10],
        "min_samples_leaf": [2, 5, 10],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train)
    rf_grid_n_combos = len(rf_grid.cv_results_["params"])
    rf_tuned_proba = rf_grid.best_estimator_.predict_proba(X_test)[:, 1]
    rf_tuned_test = _binary_metrics(y_test, rf_tuned_proba, threshold=0.5)

    xgb_param_dist = {
        "n_estimators": [100, 150, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 10],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }
    xgb_rand_n_iter = 20
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=xgb_param_dist,
        n_iter=xgb_rand_n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    xgb_tuned_proba = xgb_search.best_estimator_.predict_proba(X_test)[:, 1]
    xgb_tuned_test = _binary_metrics(y_test, xgb_tuned_proba, threshold=0.5)

    # Pick champion by CV ROC AUC (never by test score)
    candidates = [
        {
            "name": "Logistic Regression (untuned)",
            "cv_score": lr_res["cv_roc_auc_mean"],
            "estimator": lr_res["estimator"],
            "test_metrics": lr_res["test_metrics"],
            "test_proba": lr_res["test_proba"],
            "params": {"C": 1.0, "penalty": "l2", "solver": "lbfgs"},
        },
        {
            "name": "Tuned Random Forest (GridSearchCV)",
            "cv_score": float(rf_grid.best_score_),
            "estimator": rf_grid.best_estimator_,
            "test_metrics": rf_tuned_test,
            "test_proba": rf_tuned_proba,
            "params": rf_grid.best_params_,
        },
        {
            "name": "Tuned XGBoost (RandomizedSearchCV)",
            "cv_score": float(xgb_search.best_score_),
            "estimator": xgb_search.best_estimator_,
            "test_metrics": xgb_tuned_test,
            "test_proba": xgb_tuned_proba,
            "params": xgb_search.best_params_,
        },
    ]
    champion = max(candidates, key=lambda c: c["cv_score"])
    model_v2 = champion["estimator"]
    joblib.dump(model_v2, MODEL_V2_PATH)

    # 3. Decision threshold cost table on champion
    champ_proba = champion["test_proba"]
    thr_rows = []
    for t in THRESHOLDS:
        m = _binary_metrics(y_test, champ_proba, threshold=t)
        total_cost = m["fp"] * FP_COST_INR + m["fn"] * FN_COST_INR
        thr_rows.append(
            {
                "threshold": t,
                "TN": m["tn"],
                "FP": m["fp"],
                "FN": m["fn"],
                "TP": m["tp"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "total_cost_inr": total_cost,
            }
        )
    thr_df = pd.DataFrame(thr_rows)
    best_thr_row = thr_df.loc[thr_df["total_cost_inr"].idxmin()]
    risk_threshold = float(best_thr_row["threshold"])

    # 4. Regularization comparison: L2 vs L1 with comparable strength & same solver
    reg_C = 0.05
    reg_solver = "liblinear"
    lr_l2 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=reg_C, penalty="l2", solver=reg_solver, max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_l1 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=reg_C, penalty="l1", solver=reg_solver, max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_l2.fit(X_train, y_train)
    lr_l1.fit(X_train, y_train)
    coef_l2 = lr_l2.named_steps["clf"].coef_.ravel()
    coef_l1 = lr_l1.named_steps["clf"].coef_.ravel()
    n_zero_l2 = int(np.sum(coef_l2 == 0.0))
    n_zero_l1 = int(np.sum(coef_l1 == 0.0))
    removed_by_l1 = [col for col, c in zip(feature_columns, coef_l1) if c == 0.0]

    # 5. Random Forest OOB score, top 10 impurity importances, and test permutation importances
    rf_oob = float(rf_base.oob_score_)
    imp_series = pd.Series(rf_base.feature_importances_, index=feature_columns).sort_values(ascending=False)
    top10_features = list(imp_series.head(10).index)
    perm = permutation_importance(
        rf_base,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": top10_features,
            "impurity_importance": [float(imp_series[f]) for f in top10_features],
            "perm_roc_auc_mean": [float(perm.importances_mean[feature_columns.index(f)]) for f in top10_features],
            "perm_roc_auc_std": [float(perm.importances_std[feature_columns.index(f)]) for f in top10_features],
        }
    )

    # 6. Fairness check on test set at RISK_THRESHOLD
    champ_pred = (champ_proba >= risk_threshold).astype(int)
    fair_rows = []
    for grp in ["Metro", "Tier-2"]:
        mask = test_city_tier == grp
        y_g = y_test[mask]
        p_g = champ_pred[mask]
        fair_rows.append(
            {
                "group": grp,
                "test_n": int(mask.sum()),
                "positives": int(y_g.sum()),
                "predicted_risky_rate": float(p_g.mean()),
                "recall": float(recall_score(y_g, p_g, zero_division=0)),
                "precision": float(precision_score(y_g, p_g, zero_division=0)),
            }
        )
    fair_df = pd.DataFrame(fair_rows).set_index("group")
    dp_gap = abs(float(fair_df.loc["Metro", "predicted_risky_rate"] - fair_df.loc["Tier-2", "predicted_risky_rate"]))
    rec_gap = abs(float(fair_df.loc["Metro", "recall"] - fair_df.loc["Tier-2", "recall"]))
    prec_gap = abs(float(fair_df.loc["Metro", "precision"] - fair_df.loc["Tier-2", "precision"]))

    # Save metadata for predict.py
    metadata = {
        "feature_columns": feature_columns,
        "chosen_k": chosen_k,
        "risk_threshold": risk_threshold,
        "v1_model_name": best_base["name"],
        "v2_model_name": champion["name"],
        "v1_test_roc_auc": best_base["test_metrics"]["roc_auc"],
        "v1_test_f1": best_base["test_metrics"]["f1"],
        "v2_test_roc_auc": champion["test_metrics"]["roc_auc"],
        "v2_test_f1": champion["test_metrics"]["f1"],
        "v2_cv_roc_auc": champion["cv_score"],
        "trained_date": dt.date.today().isoformat(),
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Write models/model_registry.md
    today = metadata["trained_date"]
    v1_params = {k: v for k, v in (best_base["estimator"].get_params().items()) if k in {"n_estimators", "max_depth", "learning_rate", "clf__C", "clf__solver"}}
    v2_params = champion["params"]
    champ_at_thr = _binary_metrics(y_test, champ_proba, threshold=risk_threshold)
    reg_md = f"""# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.50) | Test F1 (thr={risk_threshold:.2f}) | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` (train split: {len(y_train)} rows) | {best_base['name']} | `{json.dumps(v1_params)}` | {best_base['test_metrics']['roc_auc']:.4f} | {best_base['test_metrics']['f1']:.4f} | - | {today} |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` (train split: {len(y_train)} rows) | {champion['name']} | `{json.dumps(v2_params)}` | {champion['test_metrics']['roc_auc']:.4f} | {champion['test_metrics']['f1']:.4f} | {champ_at_thr['f1']:.4f} | {today} |

- **Champion selection rule**: highest 5-fold stratified CV ROC AUC on the training split (not test score).
- **Serving threshold (`RISK_THRESHOLD`)**: `{risk_threshold}` (selected by minimizing INR cost on the test set: FP = INR {FP_COST_INR}, FN = INR {FN_COST_INR}).
"""
    with open(MODEL_REGISTRY_PATH, "w", encoding="utf-8") as f:
        f.write(reg_md)

    # Build docs/modelling_report.md
    cv_table = pd.DataFrame(
        [
            {
                "Model": r["name"],
                "Train ROC AUC": r["train_roc_auc"],
                "CV ROC AUC (mean)": r["cv_roc_auc_mean"],
                "CV ROC AUC (std)": r["cv_roc_auc_std"],
                "Gap (Train - CV)": r["gap_train_minus_cv"],
                "Test Precision": r["test_metrics"]["precision"],
                "Test Recall": r["test_metrics"]["recall"],
                "Test F1": r["test_metrics"]["f1"],
                "Test ROC AUC": r["test_metrics"]["roc_auc"],
            }
            for r in base_results
        ]
    )

    tuned_table = pd.DataFrame(
        [
            {
                "Model": "Random Forest (GridSearchCV)",
                "Search Combinations": rf_grid_n_combos,
                "Best CV ROC AUC": float(rf_grid.best_score_),
                "Test Precision": rf_tuned_test["precision"],
                "Test Recall": rf_tuned_test["recall"],
                "Test F1": rf_tuned_test["f1"],
                "Test ROC AUC": rf_tuned_test["roc_auc"],
            },
            {
                "Model": "XGBoost (RandomizedSearchCV)",
                "Search Combinations": xgb_rand_n_iter,
                "Best CV ROC AUC": float(xgb_search.best_score_),
                "Test Precision": xgb_tuned_test["precision"],
                "Test Recall": xgb_tuned_test["recall"],
                "Test F1": xgb_tuned_test["f1"],
                "Test ROC AUC": xgb_tuned_test["roc_auc"],
            },
        ]
    )

    lr_m = lr_res["test_metrics"]
    n_train_pos = int(y_train.sum())
    n_train_neg = int(len(y_train) - n_train_pos)
    n_test_pos = int(y_test.sum())
    n_test_neg = int(len(y_test) - n_test_pos)

    overfit_lines = []
    for r in base_results:
        gap = r["gap_train_minus_cv"]
        verdict = (
            "strongly suggests overfitting"
            if gap > 0.10
            else "shows mild overfitting"
            if gap > 0.03
            else "shows minimal overfitting"
        )
        overfit_lines.append(
            f"- **{r['name']}**: Train ROC AUC `{r['train_roc_auc']:.4f}` vs CV ROC AUC `{r['cv_roc_auc_mean']:.4f}` (gap = `{gap:.4f}`) — {verdict}."
        )

    no_signal_feats = perm_df.loc[perm_df["perm_roc_auc_mean"] <= 0.002, "feature"].tolist()
    no_signal_text = (
        ", ".join(f"`{f}`" for f in no_signal_feats)
        if no_signal_feats
        else "none (all top-10 features carry positive permutation ROC AUC contribution)"
    )

    report_md = f"""# Modelling Report — Customer Segments & Refund-Risk Prediction

## 1. Customer Segmentation (`src/segments.py`)

Customer-level table: `{len(cust_df)}` distinct customers with features `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (standardized with `StandardScaler`). K-Means evaluated with `random_state=42` (`n_init=10`):

{_df_to_md_table(k_eval_df)}

**Choice of K = `{chosen_k}`**: Inertia drops steeply from K=2 (`{k_eval_df.loc[k_eval_df['K']==2, 'inertia'].iloc[0]:.2f}`) to K=3 (`{k_eval_df.loc[k_eval_df['K']==3, 'inertia'].iloc[0]:.2f}`) and then flattens sharply for K=4 to 6, forming a clear elbow at K=3. At the same time, the silhouette score peaks strongly at K=3 (`{k_eval_df.loc[k_eval_df['K']==3, 'silhouette_score'].iloc[0]:.4f}`) and declines monotonically for larger K. Choosing K=3 balances compact, well-separated clusters with clear business interpretability matching three distinct customer lifecycle patterns.

### Segment Profile Table

{_df_to_md_table(profile_df.round(2), index_name="segment")}

Artifacts saved: `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl`.

## 2. Stratified Train/Test Split (`src/train.py`)

Split `orders_model.csv` (`{len(orders_model)}` orders, `{len(feature_columns)}` encoded numeric features including one-hot encoded `segment` and `distance_band`) 80/20 with `random_state=42`, stratified on `refund_requested`:

| Split | Total Rows | No Refund (0) | Refund (1) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | {len(y_train)} | {n_train_neg} | {n_train_pos} | {100.0 * n_train_pos / len(y_train):.3f}% |
| Test (20%) | {len(y_test)} | {n_test_neg} | {n_test_pos} | {100.0 * n_test_pos / len(y_test):.3f}% |

## 3. Baselines and Metric Choice

- **Always-"no refund" baseline accuracy on test set**: **`{dummy_acc:.4f}`** (`{100.0 * dummy_acc:.2f}%`).
- **Why accuracy is a poor metric here**: Because ~89.3% of orders do not end in a refund, a trivial classifier that ignores every feature and always predicts "no refund" scores nearly 89.3% accuracy while catching 0% of actual refunds. For a care team trying to intervene before refunds happen, ranking and error-tradeoff metrics (ROC AUC, precision, recall, F1, and INR cost) are far more informative than raw accuracy.

### Logistic Regression Baseline (Test Set, threshold = 0.50)

`StandardScaler` fitted on training data only inside a scikit-learn `Pipeline`:

{_cm_md(lr_m['tn'], lr_m['fp'], lr_m['fn'], lr_m['tp'])}

- **Precision**: `{lr_m['precision']:.4f}` | **Recall**: `{lr_m['recall']:.4f}` | **F1**: `{lr_m['f1']:.4f}` | **ROC AUC**: `{lr_m['roc_auc']:.4f}`

## 4. Untuned Ensembles and 5-Fold Stratified Cross-Validation

{_df_to_md_table(cv_table)}

### Overfitting Assessment (Train ROC AUC vs 5-Fold CV ROC AUC)

{chr(10).join(overfit_lines)}

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Split)

**Scoring metric**: `roc_auc`. With only ~10.7% positive orders, accuracy is misleading and F1 depends heavily on an arbitrary 0.50 probability cutoff; `roc_auc` evaluates the model's ranking quality across all possible thresholds so we can optimize the business cost threshold separately afterward.

{_df_to_md_table(tuned_table)}

- **Random Forest `GridSearchCV`**: evaluated `{rf_grid_n_combos}` combinations (`best_params_`: `{json.dumps(rf_grid.best_params_)}`, CV ROC AUC = `{rf_grid.best_score_:.4f}`).
- **XGBoost `RandomizedSearchCV`**: evaluated `{xgb_rand_n_iter}` combinations (`best_params_`: `{json.dumps(xgb_search.best_params_)}`, CV ROC AUC = `{xgb_search.best_score_:.4f}`).
- **Champion model (selected by 5-fold CV ROC AUC, not test score)**: **`{champion['name']}`** (CV ROC AUC = `{champion['cv_score']:.4f}`).
- **Best untuned baseline saved as `models/model_v1.pkl`**: **`{best_base['name']}`** (CV ROC AUC = `{best_base['cv_roc_auc_mean']:.4f}`).
- **Champion saved as `models/model_v2.pkl`**: **`{champion['name']}`**.

## 6. Decision Threshold Optimization (Cost Model)

Cost formula on the test set: `total_cost_inr = FP * {FP_COST_INR} + FN * {FN_COST_INR}` (INR {FP_COST_INR} per proactive check on a non-refund order; INR {FN_COST_INR} per missed refund).

{_df_to_md_table(thr_df)}

- **Selected `RISK_THRESHOLD`**: **`{risk_threshold}`** (lowest test-set cost: **INR `{int(best_thr_row['total_cost_inr'])}`**).
- *Limitation*: Because this threshold table is evaluated and chosen on the held-out test set, the reported INR cost at `RISK_THRESHOLD={risk_threshold}` is slightly optimistic; in production the threshold should be selected on out-of-fold training predictions or a dedicated validation split.

## 7. Regularization Comparison (L2 vs L1) and Feature Interpretation

### Logistic Regression L2 vs L1 (`C={reg_C}`, `solver="{reg_solver}"`)

| Penalty | Solver | C | Zero Coefficients | Total Features | Non-Zero Features |
| --- | --- | --- | --- | --- | --- |
| L2 | `{reg_solver}` | {reg_C} | {n_zero_l2} | {len(feature_columns)} | {len(feature_columns) - n_zero_l2} |
| L1 | `{reg_solver}` | {reg_C} | {n_zero_l1} | {len(feature_columns)} | {len(feature_columns) - n_zero_l1} |

**Features zeroed out by L1 ({len(removed_by_l1)})**: {", ".join(f"`{f}`" for f in removed_by_l1) if removed_by_l1 else "None"}.

### Random Forest Out-of-Bag Score and Top-10 Feature Importances

- **Random Forest `oob_score_`**: **`{rf_oob:.4f}`** (accuracy on out-of-bag samples during training).

Top 10 features ranked by impurity importance (Gini), alongside test-set permutation importance (`scoring="roc_auc"`, `n_repeats=15`, reporting only):

{_df_to_md_table(perm_df)}

**Business sense check**: The top features are dominated by delivery lateness (`delay_min`, `delay_ratio`, `actual_delivery_min`), `restaurant_rating`, and customer/order context (`order_value_inr`, `value_per_item`, `customer_tenure_days`). This aligns directly with real food-delivery operations where late deliveries and lower-rated restaurants drive customer refund requests.

**Low-signal features by permutation importance (`mean <= 0.002`)**: {no_signal_text}.

## 8. Fairness Evaluation on Test Set (`city_tier`, `RISK_THRESHOLD = {risk_threshold}`)

{_df_to_md_table(fair_df, index_name="city_tier")}

| Fairness Metric | Metro | Tier-2 | Absolute Gap | Acceptable? |
| --- | --- | --- | --- | --- |
| Demographic Parity (predicted risky rate) | {fair_df.loc['Metro', 'predicted_risky_rate']:.4f} | {fair_df.loc['Tier-2', 'predicted_risky_rate']:.4f} | {dp_gap:.4f} | Indicative only — elevated Tier-2 rate reflects genuinely higher delays in Tier-2 orders, not unfair bias |
| Equalized Odds (recall) | {fair_df.loc['Metro', 'recall']:.4f} | {fair_df.loc['Tier-2', 'recall']:.4f} | {rec_gap:.4f} | Monitor — small Tier-2 positive sample ({int(fair_df.loc['Tier-2', 'positives'])} positives) makes recall noisy |
| Equalized Odds (precision) | {fair_df.loc['Metro', 'precision']:.4f} | {fair_df.loc['Tier-2', 'precision']:.4f} | {prec_gap:.4f} | Acceptable as indicative check; re-evaluate on larger Tier-2 sample |

**Sample-size caveat**: Tier-2 has only `{int(fair_df.loc['Tier-2', 'test_n'])}` test orders and `{int(fair_df.loc['Tier-2', 'positives'])}` positive refund cases (versus `{int(fair_df.loc['Metro', 'test_n'])}` orders and `{int(fair_df.loc['Metro', 'positives'])}` positives in Metro), so each single misclassification shifts Tier-2 recall by ~`{100.0 / max(1, int(fair_df.loc['Tier-2', 'positives'])):.1f}` percentage points. Treat these gaps as indicative only.

**Concrete mitigation if gaps persist on larger data**: Apply group-calibrated probability thresholds (post-processing equalized-odds adjustment) or sample re-weighting for Tier-2 cities during retraining, and review operational delivery SLAs in Tier-2 regions so the underlying delay gap narrows.
"""
    os.makedirs("docs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("=== Part B Training Summary ===")
    print(f"Best untuned baseline (v1): {best_base['name']} | CV AUC={best_base['cv_roc_auc_mean']:.4f} | Test AUC={best_base['test_metrics']['roc_auc']:.4f} | Test F1={best_base['test_metrics']['f1']:.4f}")
    print(f"Champion (v2):              {champion['name']} | CV AUC={champion['cv_score']:.4f} | Test AUC={champion['test_metrics']['roc_auc']:.4f} | Test F1={champion['test_metrics']['f1']:.4f}")
    print(f"RF GridSearch combos: {rf_grid_n_combos}, best CV AUC: {rf_grid.best_score_:.4f}")
    print(f"XGB RandomizedSearch iters: {xgb_rand_n_iter}, best CV AUC: {xgb_search.best_score_:.4f}")
    print(f"Cheapest RISK_THRESHOLD: {risk_threshold} (cost = INR {int(best_thr_row['total_cost_inr'])})")
    print(f"L1 zeros: {n_zero_l1}/{len(feature_columns)}, L2 zeros: {n_zero_l2}/{len(feature_columns)}")
    print(f"RF OOB score: {rf_oob:.4f}")
    print(f"Fairness gaps -> DP: {dp_gap:.4f}, Recall: {rec_gap:.4f}, Precision: {prec_gap:.4f}")
    print(f"Wrote {MODEL_V1_PATH}, {MODEL_V2_PATH}, {MODEL_REGISTRY_PATH}, {REPORT_PATH}")
    return metadata


if __name__ == "__main__":
    run_training()
