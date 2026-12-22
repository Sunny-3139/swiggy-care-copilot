"""Part A: Feature engineering for the refund-risk pipeline."""
from __future__ import annotations

import os

import pandas as pd

from src.data import CLEAN_ORDERS_PATH

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_BINS = [0.0, 2.0, 4.0, 6.0, 9.0, 15.0]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-15km"]

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build unscaled ML features from a cleaned orders DataFrame.

    Uses fixed category lists and explicit bin edges so single-row inference
    (Part F) yields the exact same columns as batch training.
    """
    work = df.copy()

    # Parse order_date if it is a string (e.g., from CSV or JSON API request)
    if not pd.api.types.is_datetime64_any_dtype(work["order_date"]):
        parsed = pd.to_datetime(work["order_date"], format="%Y-%m-%d", errors="coerce")
        fallback_mask = parsed.isna()
        if fallback_mask.any():
            parsed.loc[fallback_mask] = pd.to_datetime(
                work.loc[fallback_mask, "order_date"], format="%d-%m-%Y"
            )
        work["order_date"] = parsed

    out = pd.DataFrame(index=work.index)

    # Identifiers (retained for joins and API traceability)
    out["order_id"] = work["order_id"]
    out["customer_id"] = work["customer_id"]

    # Date-time features
    out["order_month"] = work["order_date"].dt.month.astype(int)
    out["order_dayofweek"] = work["order_date"].dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Core numeric columns retained
    numeric_cols = [
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
    ]
    for col in numeric_cols:
        out[col] = work[col].astype(float)

    if "is_high_value_order" in work.columns:
        out["is_high_value_order"] = work["is_high_value_order"].astype(bool).astype(int)

    # Derived features
    out["delay_min"] = (
        work["actual_delivery_min"].astype(float) - work["promised_eta_min"].astype(float)
    )
    out["delay_ratio"] = out["delay_min"] / work["promised_eta_min"].astype(float)
    out["value_per_item"] = (
        work["order_value_inr"].astype(float) / work["items_count"].astype(float)
    )

    # Binned distance_band (covering full range with no NaNs)
    out["distance_band"] = pd.cut(
        work["delivery_distance_km"].astype(float),
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=True,
    ).astype(str)

    # Ordinal encoding: Basic < Silver < Gold
    out["membership_level_code"] = (
        work["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    )

    # One-hot encoding for nominal columns with fixed vocabularies
    for col, categories in NOMINAL_CATEGORIES.items():
        for cat in categories:
            safe_cat = cat.replace(" ", "_")
            out[f"{col}_{safe_cat}"] = (work[col] == cat).astype(int)

    # Retain target when present
    if "refund_requested" in work.columns:
        out["refund_requested"] = work["refund_requested"].astype(int)

    return out


def main() -> None:
    """Load cleaned orders, build features, and save to data/processed/orders_features.csv."""
    clean = pd.read_csv(CLEAN_ORDERS_PATH)
    feats = build_features(clean)
    os.makedirs(os.path.dirname(FEATURES_PATH), exist_ok=True)
    feats.to_csv(FEATURES_PATH, index=False)
    print(f"Features saved to {FEATURES_PATH}: {feats.shape}")
    print(f"distance_band nulls: {feats['distance_band'].isna().sum()}")
    print(f"distance_band counts:\n{feats['distance_band'].value_counts().sort_index()}")
    print(f"membership_level_code counts:\n{feats['membership_level_code'].value_counts().sort_index()}")


if __name__ == "__main__":
    main()
