"""Part B: Customer segmentation with K-Means and segment profiling."""
from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_PATH

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
ORDERS_MODEL_PATH = os.path.join("data", "processed", "orders_model.csv")
CUSTOMER_SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")


def build_customer_table(features_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one row per customer_id with the three segmentation metrics."""
    cust = (
        features_df.groupby("customer_id", as_index=False)[SEGMENT_FEATURES]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(
    cust_df: pd.DataFrame, k_values: range = range(2, 7), random_state: int = 42
) -> tuple[StandardScaler, np.ndarray, pd.DataFrame]:
    """Scale customer features and evaluate K-Means inertia & silhouette across K."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[SEGMENT_FEATURES].to_numpy(dtype=float))

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "K": k,
                "inertia": float(km.inertia_),
                "silhouette_score": sil,
            }
        )
    return scaler, X_scaled, pd.DataFrame(rows)


def name_segments(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign intuitive business names to segments based on their mean profile."""
    names: dict[int, str] = {}
    remaining = set(profile_df.index.tolist())

    # Highest avg_order_value_inr -> High-Value Regulars
    hv = max(remaining, key=lambda s: profile_df.loc[s, "avg_order_value_inr"])
    names[hv] = "High-Value Regulars"
    remaining.remove(hv)

    # Highest orders_last_90d among remaining -> Loyal Frequent
    if remaining:
        lf = max(remaining, key=lambda s: profile_df.loc[s, "orders_last_90d"])
        names[lf] = "Loyal Frequent"
        remaining.remove(lf)

    # Remaining -> New / Occasional
    for idx, s in enumerate(sorted(remaining)):
        names[s] = "New / Occasional" if idx == 0 else f"Segment {s}"

    return names


def fit_segments(
    features_path: str = FEATURES_PATH,
    chosen_k: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run K-Means evaluation, fit chosen K, save artifacts, and return summary."""
    feats = pd.read_csv(features_path)
    cust_df = build_customer_table(feats)
    scaler, X_scaled, eval_df = evaluate_k_range(
        cust_df, k_values=range(2, 7), random_state=random_state
    )

    final_km = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    cust_df["segment"] = final_km.fit_predict(X_scaled).astype(int)

    # Merge segment onto orders_features
    mapping_df = cust_df[["customer_id", "segment"]].copy()
    orders_model = feats.merge(mapping_df, on="customer_id", how="left")

    # Build profile table
    cust_counts = cust_df.groupby("segment")["customer_id"].count().rename("customers")
    cust_means = cust_df.groupby("segment")[SEGMENT_FEATURES].mean()
    ord_stats = orders_model.groupby("segment")["refund_requested"].agg(
        orders="count",
        refund_rate_pct=lambda s: 100.0 * s.mean(),
    )
    profile = pd.concat([cust_counts, cust_means, ord_stats], axis=1)
    seg_names = name_segments(profile)
    profile["business_name"] = [seg_names[s] for s in profile.index]
    profile = profile[
        [
            "business_name",
            "customers",
            "orders",
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days",
            "refund_rate_pct",
        ]
    ]

    # Save artifacts
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    orders_model.to_csv(ORDERS_MODEL_PATH, index=False)
    mapping_df.to_csv(CUSTOMER_SEGMENTS_PATH, index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": final_km,
            "features": SEGMENT_FEATURES,
            "segment_names": seg_names,
            "chosen_k": chosen_k,
        },
        SEGMENTER_PATH,
    )

    return {
        "n_customers": len(cust_df),
        "n_orders": len(orders_model),
        "chosen_k": chosen_k,
        "eval_table": eval_df,
        "profile_table": profile,
        "segment_names": seg_names,
    }


def main() -> None:
    """Fit customer segments and print summary tables."""
    res = fit_segments(chosen_k=3)
    print(f"Customers: {res['n_customers']}, Orders: {res['n_orders']}")
    print("\nK evaluation:")
    print(res["eval_table"].to_string(index=False))
    print("\nSegment profile:")
    print(res["profile_table"].round(2).to_string())


if __name__ == "__main__":
    main()
