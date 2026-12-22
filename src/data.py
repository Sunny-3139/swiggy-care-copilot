"""Part A: Data loading, auditing, cleaning, and exploratory report generation."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

RAW_ORDERS_PATH = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")

EDA_COLUMNS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]


def read_orders(path: str = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Load tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural audit details for an orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(include=[np.number]),
    }


def iqr_bounds(series: pd.Series) -> tuple[float, float, float, float, float]:
    """Return (Q1, Q3, IQR, lower_fence, upper_fence) for the 1.5 x IQR rule."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return q1, q3, iqr, lower, upper


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: deduplicate, parse dates, impute nulls, flag IQR outliers."""
    out = df.copy()
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")

    rating_median = float(out["restaurant_rating"].median())
    age_median = float(out["customer_age"].median())
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_median)
    out["customer_age"] = out["customer_age"].fillna(age_median)

    _, _, _, lower, upper = iqr_bounds(out["order_value_inr"])
    out["is_high_value_order"] = (
        (out["order_value_inr"] < lower) | (out["order_value_inr"] > upper)
    ).astype(bool)

    return out


def _df_to_md_table(df: pd.DataFrame, index_name: str | None = None) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    work = df.copy()
    if index_name is not None:
        work.insert(0, index_name, work.index.astype(str))
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in work.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if abs(v) < 1000 else f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_data_audit(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: str = os.path.join("docs", "data_audit.md"),
) -> None:
    """Generate docs/data_audit.md from raw and cleaned orders."""
    import platform
    import sys

    audit = audit_orders(raw_df)
    q1, q3, iqr, lower, upper = iqr_bounds(clean_df["order_value_inr"])
    n_high = int(clean_df["is_high_value_order"].sum())
    n_extreme = int((clean_df["order_value_inr"] >= 4500).sum())

    dedup = raw_df.drop_duplicates(keep="first")
    rating_med = float(dedup["restaurant_rating"].median())
    rating_mean = float(dedup["restaurant_rating"].mean())
    age_med = float(dedup["customer_age"].median())
    age_mean = float(dedup["customer_age"].mean())
    n_unique_orders = int(clean_df["order_id"].nunique())
    n_unique_cust = int(clean_df["customer_id"].nunique())
    refund_sum = int(clean_df["refund_requested"].sum())
    refund_pct = 100.0 * clean_df["refund_requested"].mean()

    col_summary = pd.DataFrame(
        {
            "dtype": audit["dtypes"],
            "missing_raw": audit["missing_counts"],
            "missing_pct_raw": (100.0 * audit["missing_counts"] / len(raw_df)).round(2),
            "missing_after_dedup": dedup.isna().sum(),
        }
    )

    desc = audit["describe"].T.round(4)

    md = f"""# Data Audit — Swiggy Care Copilot

## Versions and Raw Dataset Overview

- **Python**: `{platform.python_version()}` ({sys.executable.split(os.sep)[-1]})
- **NumPy**: `{np.__version__}`
- **pandas**: `{pd.__version__}`
- **Raw orders shape**: `{audit['shape'][0]}` rows x `{audit['shape'][1]}` columns
- **Exact duplicate rows in raw orders**: `{audit['duplicate_rows']}`
- **Unique orders after deduplication**: `{n_unique_orders}`
- **Unique customers**: `{n_unique_cust}`
- **Positive target (`refund_requested == 1`)**: `{refund_sum}` / `{len(clean_df)}` (`{refund_pct:.3f}%`)
- **Total missing cells in raw orders**: `{int(audit['missing_counts'].sum())}`

## Column Data Types and Missing Values (Raw Orders)

{_df_to_md_table(col_summary, index_name="column")}

## Numeric Summary (`df.describe()` on Raw Orders)

{_df_to_md_table(desc, index_name="column")}

## Cleaning Decisions (`src/data.py:clean_orders`)

1. **Deduplication**: Removed `{audit['duplicate_rows']}` exact duplicate rows using `drop_duplicates(keep="first")`, leaving `{len(clean_df)}` unique orders (`{n_unique_orders}` unique `order_id` values).
2. **Date parsing**: Converted `order_date` from `DD-MM-YYYY` text to datetime using explicit format `"%d-%m-%Y"` so day and month are never swapped.
3. **Missing value imputation**:
   - `restaurant_rating` (`{int(raw_df['restaurant_rating'].isna().sum())}` missing raw, `{int(dedup['restaurant_rating'].isna().sum())}` after dedup): imputed with the **median** (`{rating_med:.1f}`; mean is `{rating_mean:.3f}`). Median is robust to bounded skew and preserves a valid discrete restaurant rating scale (`2.5` to `5.0`).
   - `customer_age` (`{int(raw_df['customer_age'].isna().sum())}` missing raw, `{int(dedup['customer_age'].isna().sum())}` after dedup): imputed with the **median** (`{age_med:.1f}`; mean is `{age_mean:.3f}`). Median avoids introducing fractional ages or being shifted by extreme age groups.
   - Verification after cleaning: `{int(clean_df.isna().sum().sum())}` missing values remain, and `order_id` is unique across all `{len(clean_df)}` rows.
4. **Outlier handling (`is_high_value_order`)**:
   - Using the 1.5 x IQR rule on deduplicated `order_value_inr`: Q1 = `{q1:.2f}` INR, Q3 = `{q3:.2f}` INR, IQR = `{iqr:.2f}` INR, lower fence = `{lower:.2f}` INR, upper fence = `{upper:.2f}` INR.
   - This flags **`{n_high}`** orders (`{100.0 * n_high / len(clean_df):.2f}%` of cleaned orders), including the `{n_extreme}` injected extreme values (`>= 4500` INR).
   - **Why flagging rather than deleting is right here**: In food delivery, high-value orders (family meals, group orders, large biryani orders) are legitimate business events rather than data-entry errors. Deleting ~`{100.0 * n_high / len(clean_df):.1f}%` of orders would discard real high-revenue cases where refund risk carries the largest financial impact and would distort downstream refund-rate estimates.

## Feature Engineering Decisions (`src/features.py:build_features`)

- **Date-time features**: `order_month`, `order_dayofweek` (Monday = 0, Sunday = 6), and `is_weekend` (1 for Saturday/Sunday, else 0) derived from `order_date`.
- **Derived ratios and differences**:
  - `delay_min = actual_delivery_min - promised_eta_min`
  - `delay_ratio = delay_min / promised_eta_min`
  - `value_per_item = order_value_inr / items_count`
- **Binned distance (`distance_band`)**: Manually chosen bin edges `[0.0, 2.0, 4.0, 6.0, 9.0, 15.0]` km (right-inclusive) covering the full range (`{clean_df['delivery_distance_km'].min():.1f}` to `{clean_df['delivery_distance_km'].max():.1f}` km) with labels `["0-2km", "2-4km", "4-6km", "6-9km", "9-15km"]`. Zero missing bands occur.
- **Ordinal encoding (`membership_level_code`)**: Explicit mapping `{{"Basic": 0, "Silver": 1, "Gold": 2}}`. An alphabetical integer encoding would assign `Basic=0, Gold=1, Silver=2`, falsely placing `Gold` between `Basic` and `Silver` and inverting the loyalty hierarchy. That would mislead linear and distance-based models about how higher membership tenure affects refund risk.
- **One-hot encoding**: Nominal columns `city_tier`, `cuisine_category`, `payment_mode`, and `weather` are one-hot encoded with fixed category vocabularies so single-row inference (`predict_one`) always produces identical columns.
- **Deferred scaling and known simplification**: Feature scaling is intentionally omitted from `build_features` and performed inside the Part B modelling pipeline (`StandardScaler` fitted on training rows only) so that test-set means and standard deviations never leak into the trained model. As a known simplification by design, the cleaning imputation medians, IQR outlier fence (Part A), and customer segmentation scaler/K-Means (Part B) are computed on all rows before the train/test split.
"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md)


def write_eda_findings(
    clean_df: pd.DataFrame,
    output_path: str = os.path.join("docs", "eda_findings.md"),
) -> None:
    """Compute EDA statistics on cleaned unique orders and write docs/eda_findings.md."""
    # (a) Five-number summary + skewness
    five_num_rows = []
    skews: dict[str, float] = {}
    for col in EDA_COLUMNS:
        s = clean_df[col]
        sk = float(s.skew())
        skews[col] = sk
        five_num_rows.append(
            {
                "column": col,
                "min": float(s.min()),
                "Q1": float(s.quantile(0.25)),
                "median": float(s.median()),
                "Q3": float(s.quantile(0.75)),
                "max": float(s.max()),
                "skewness": round(sk, 4),
            }
        )
    five_df = pd.DataFrame(five_num_rows).set_index("column")
    most_skewed = max(skews, key=lambda k: abs(skews[k]))

    # (b) 1.5 x IQR outlier counts
    outlier_rows = []
    for col in EDA_COLUMNS:
        s = clean_df[col]
        q1, q3, iqr, lower, upper = iqr_bounds(s)
        n_low = int((s < lower).sum())
        n_high = int((s > upper).sum())
        outlier_rows.append(
            {
                "column": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "lower_fence": round(lower, 2),
                "upper_fence": round(upper, 2),
                "below_lower": n_low,
                "above_upper": n_high,
                "total_outliers": n_low + n_high,
                "pct_outliers": round(100.0 * (n_low + n_high) / len(clean_df), 2),
            }
        )
    out_df = pd.DataFrame(outlier_rows).set_index("column")

    # (c) Correlation with refund_requested sorted by |r|
    num_df = clean_df.select_dtypes(include=[np.number, bool]).copy()
    num_df["is_high_value_order"] = num_df["is_high_value_order"].astype(int)
    corrs = (
        num_df.drop(columns=["refund_requested"])
        .corrwith(num_df["refund_requested"])
        .rename("pearson_r")
    )
    corr_df = pd.DataFrame(
        {
            "pearson_r": corrs,
            "abs_r": corrs.abs(),
        }
    ).sort_values("abs_r", ascending=False)

    # (d) Refund rate by city_tier, payment_mode, weather
    def _group_rate(col: str) -> pd.DataFrame:
        g = clean_df.groupby(col)["refund_requested"].agg(
            orders="count",
            refunds="sum",
            refund_rate_pct=lambda x: round(100.0 * x.mean(), 2),
        )
        return g.sort_values("refund_rate_pct", ascending=False)

    tier_df = _group_rate("city_tier")
    pay_df = _group_rate("payment_mode")
    weather_df = _group_rate("weather")

    md = f"""# Exploratory Data Analysis Findings

All statistics below are computed on the deduplicated, cleaned orders table (`data/processed/orders_clean.csv`, `{len(clean_df)}` unique orders).

## (a) Five-Number Summary and Skewness

{_df_to_md_table(five_df, index_name="column")}

**Most skewed column**: `{most_skewed}` (sample skewness `{skews[most_skewed]:.4f}`). Its right tail is heavily stretched by both the log-normal spending distribution across customer tiers and the injected extreme high-value orders (up to `{clean_df['order_value_inr'].max():.0f}` INR), pulling the maximum far above Q3 (`{clean_df['order_value_inr'].quantile(0.75):.2f}` INR).

## (b) Outlier Counts by the 1.5 x IQR Rule

Using `lower_fence = Q1 - 1.5 * IQR` and `upper_fence = Q3 + 1.5 * IQR`:

{_df_to_md_table(out_df, index_name="column")}

Note that `order_value_inr` flags `{int(out_df.loc['order_value_inr', 'total_outliers'])}` rows (`{out_df.loc['order_value_inr', 'pct_outliers']:.2f}%`), which includes the 8 injected extreme values between 4,500 and 9,000 INR plus high-value legitimate orders from high-AOV customers.

## (c) Correlation of Numeric Columns with `refund_requested`

Sorted by absolute Pearson correlation (`|r|`):

{_df_to_md_table(corr_df, index_name="feature")}

Delivery duration (`actual_delivery_min`) has the strongest positive raw correlation with refunds, while `restaurant_rating` and `customer_tenure_days` show negative correlations.

## (d) Refund Rate by Group

### By `city_tier`

{_df_to_md_table(tier_df, index_name="city_tier")}

### By `payment_mode`

{_df_to_md_table(pay_df, index_name="payment_mode")}

### By `weather`

{_df_to_md_table(weather_df, index_name="weather")}

Rainy orders and Tier-2 city orders exhibit notably higher refund rates, consistent with the delivery-delay mechanism encoded in the synthetic data generator.
"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md)


def main() -> None:
    """Run raw audit, clean orders, save CSV, and write Part A Markdown reports."""
    raw = read_orders(RAW_ORDERS_PATH)
    clean = clean_orders(raw)
    os.makedirs(os.path.dirname(CLEAN_ORDERS_PATH), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS_PATH, index=False)
    write_data_audit(raw, clean)
    write_eda_findings(clean)
    print(f"Raw orders: {raw.shape}, dupes: {raw.duplicated().sum()}")
    print(f"Clean orders saved to {CLEAN_ORDERS_PATH}: {clean.shape}, nulls: {clean.isna().sum().sum()}")
    print(f"Unique order_id: {clean['order_id'].nunique()}, high_value flags: {clean['is_high_value_order'].sum()}")


if __name__ == "__main__":
    main()
