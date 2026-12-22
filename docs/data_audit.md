# Data Audit — Swiggy Care Copilot

## Versions and Raw Dataset Overview

- **Python**: `3.11.9` (python.exe)
- **NumPy**: `2.4.1`
- **pandas**: `3.0.0`
- **Raw orders shape**: `4080` rows x `21` columns
- **Exact duplicate rows in raw orders**: `80`
- **Unique orders after deduplication**: `4000`
- **Unique customers**: `1048`
- **Positive target (`refund_requested == 1`)**: `427` / `4000` (`10.675%`)
- **Total missing cells in raw orders**: `364`

## Column Data Types and Missing Values (Raw Orders)

| column | dtype | missing_raw | missing_pct_raw | missing_after_dedup |
| --- | --- | --- | --- | --- |
| order_id | str | 0 | 0.0000 | 0 |
| customer_id | str | 0 | 0.0000 | 0 |
| order_date | str | 0 | 0.0000 | 0 |
| order_hour | int64 | 0 | 0.0000 | 0 |
| city | str | 0 | 0.0000 | 0 |
| city_tier | str | 0 | 0.0000 | 0 |
| cuisine_category | str | 0 | 0.0000 | 0 |
| membership_level | str | 0 | 0.0000 | 0 |
| payment_mode | str | 0 | 0.0000 | 0 |
| weather | str | 0 | 0.0000 | 0 |
| items_count | int64 | 0 | 0.0000 | 0 |
| order_value_inr | int64 | 0 | 0.0000 | 0 |
| delivery_distance_km | float64 | 0 | 0.0000 | 0 |
| promised_eta_min | int64 | 0 | 0.0000 | 0 |
| actual_delivery_min | int64 | 0 | 0.0000 | 0 |
| restaurant_rating | float64 | 169 | 4.1400 | 165 |
| customer_age | float64 | 195 | 4.7800 | 189 |
| customer_tenure_days | int64 | 0 | 0.0000 | 0 |
| orders_last_90d | int64 | 0 | 0.0000 | 0 |
| avg_order_value_inr | int64 | 0 | 0.0000 | 0 |
| refund_requested | int64 | 0 | 0.0000 | 0 |

## Numeric Summary (`df.describe()` on Raw Orders)

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.00 | 17.2833 | 3.7804 | 10.0000 | 14.0000 | 18.0000 | 20.0000 | 23.0000 |
| items_count | 4080.00 | 3.5892 | 1.5836 | 1.0000 | 2.0000 | 3.0000 | 5.0000 | 9.0000 |
| order_value_inr | 4080.00 | 397.3439 | 370.3997 | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.00 |
| delivery_distance_km | 4080.00 | 4.1320 | 2.3687 | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| promised_eta_min | 4080.00 | 36.5123 | 9.9172 | 15.0000 | 29.0000 | 35.0000 | 42.0000 | 80.0000 |
| actual_delivery_min | 4080.00 | 50.9583 | 18.8397 | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 3911.00 | 4.0840 | 0.4919 | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |
| customer_age | 3885.00 | 40.7977 | 13.8887 | 18.0000 | 28.0000 | 41.0000 | 53.0000 | 65.0000 |
| customer_tenure_days | 4080.00 | 557.5735 | 293.4215 | 3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.00 |
| orders_last_90d | 4080.00 | 10.9130 | 5.7751 | 1.0000 | 5.0000 | 13.0000 | 15.0000 | 22.0000 |
| avg_order_value_inr | 4080.00 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 | 963.0000 |
| refund_requested | 4080.00 | 0.1069 | 0.3090 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

## Cleaning Decisions (`src/data.py:clean_orders`)

1. **Deduplication**: Removed `80` exact duplicate rows using `drop_duplicates(keep="first")`, leaving `4000` unique orders (`4000` unique `order_id` values).
2. **Date parsing**: Converted `order_date` from `DD-MM-YYYY` text to datetime using explicit format `"%d-%m-%Y"` so day and month are never swapped.
3. **Missing value imputation**:
   - `restaurant_rating` (`169` missing raw, `165` after dedup): imputed with the **median** (`4.1`; mean is `4.084`). Median is robust to bounded skew and preserves a valid discrete restaurant rating scale (`2.5` to `5.0`).
   - `customer_age` (`195` missing raw, `189` after dedup): imputed with the **median** (`41.0`; mean is `40.867`). Median avoids introducing fractional ages or being shifted by extreme age groups.
   - Verification after cleaning: `0` missing values remain, and `order_id` is unique across all `4000` rows.
4. **Outlier handling (`is_high_value_order`)**:
   - Using the 1.5 x IQR rule on deduplicated `order_value_inr`: Q1 = `245.00` INR, Q3 = `429.00` INR, IQR = `184.00` INR, lower fence = `-31.00` INR, upper fence = `705.00` INR.
   - This flags **`410`** orders (`10.25%` of cleaned orders), including the `8` injected extreme values (`>= 4500` INR).
   - **Why flagging rather than deleting is right here**: In food delivery, high-value orders (family meals, group orders, large biryani orders) are legitimate business events rather than data-entry errors. Deleting ~`10.2%` of orders would discard real high-revenue cases where refund risk carries the largest financial impact and would distort downstream refund-rate estimates.

## Feature Engineering Decisions (`src/features.py:build_features`)

- **Date-time features**: `order_month`, `order_dayofweek` (Monday = 0, Sunday = 6), and `is_weekend` (1 for Saturday/Sunday, else 0) derived from `order_date`.
- **Derived ratios and differences**:
  - `delay_min = actual_delivery_min - promised_eta_min`
  - `delay_ratio = delay_min / promised_eta_min`
  - `value_per_item = order_value_inr / items_count`
- **Binned distance (`distance_band`)**: Manually chosen bin edges `[0.0, 2.0, 4.0, 6.0, 9.0, 15.0]` km (right-inclusive) covering the full range (`0.4` to `14.0` km) with labels `["0-2km", "2-4km", "4-6km", "6-9km", "9-15km"]`. Zero missing bands occur.
- **Ordinal encoding (`membership_level_code`)**: Explicit mapping `{"Basic": 0, "Silver": 1, "Gold": 2}`. An alphabetical integer encoding would assign `Basic=0, Gold=1, Silver=2`, falsely placing `Gold` between `Basic` and `Silver` and inverting the loyalty hierarchy. That would mislead linear and distance-based models about how higher membership tenure affects refund risk.
- **One-hot encoding**: Nominal columns `city_tier`, `cuisine_category`, `payment_mode`, and `weather` are one-hot encoded with fixed category vocabularies so single-row inference (`predict_one`) always produces identical columns.
- **Deferred scaling and known simplification**: Feature scaling is intentionally omitted from `build_features` and performed inside the Part B modelling pipeline (`StandardScaler` fitted on training rows only) so that test-set means and standard deviations never leak into the trained model. As a known simplification by design, the cleaning imputation medians, IQR outlier fence (Part A), and customer segmentation scaler/K-Means (Part B) are computed on all rows before the train/test split.
