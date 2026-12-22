# Exploratory Data Analysis Findings

All statistics below are computed on the deduplicated, cleaned orders table (`data/processed/orders_clean.csv`, `4000` unique orders).

## (a) Five-Number Summary and Skewness

| column | min | Q1 | median | Q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.00 | 12.5939 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 | 1.0649 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 | 2.5992 |
| restaurant_rating | 2.5000 | 3.8000 | 4.1000 | 4.4000 | 5.0000 | -0.1438 |

**Most skewed column**: `order_value_inr` (sample skewness `12.5939`). Its right tail is heavily stretched by both the log-normal spending distribution across customer tiers and the injected extreme high-value orders (up to `8874` INR), pulling the maximum far above Q3 (`429.00` INR).

## (b) Outlier Counts by the 1.5 x IQR Rule

Using `lower_fence = Q1 - 1.5 * IQR` and `upper_fence = Q3 + 1.5 * IQR`:

| column | Q1 | Q3 | IQR | lower_fence | upper_fence | below_lower | above_upper | total_outliers | pct_outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245.0000 | 429.0000 | 184.0000 | -31.0000 | 705.0000 | 0 | 410 | 410 | 10.2500 |
| delivery_distance_km | 2.4000 | 5.4000 | 3.0000 | -2.1000 | 9.9000 | 0 | 105 | 105 | 2.6200 |
| actual_delivery_min | 39.0000 | 59.0000 | 20.0000 | 9.0000 | 89.0000 | 0 | 105 | 105 | 2.6200 |
| restaurant_rating | 3.8000 | 4.4000 | 0.6000 | 2.9000 | 5.3000 | 23 | 0 | 23 | 0.5700 |

Note that `order_value_inr` flags `410` rows (`10.25%`), which includes the 8 injected extreme values between 4,500 and 9,000 INR plus high-value legitimate orders from high-AOV customers.

## (c) Correlation of Numeric Columns with `refund_requested`

Sorted by absolute Pearson correlation (`|r|`):

| feature | pearson_r | abs_r |
| --- | --- | --- |
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1200 | 0.1200 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| is_high_value_order | 0.0220 | 0.0220 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0072 | 0.0072 |
| order_value_inr | 0.0032 | 0.0032 |

Delivery duration (`actual_delivery_min`) has the strongest positive raw correlation with refunds, while `restaurant_rating` and `customer_tenure_days` show negative correlations.

## (d) Refund Rate by Group

### By `city_tier`

| city_tier | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Tier-2 | 817 | 107 | 13.1000 |
| Metro | 3183 | 320 | 10.0500 |

### By `payment_mode`

| payment_mode | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Cash on Delivery | 694 | 84 | 12.1000 |
| Wallet | 406 | 46 | 11.3300 |
| Card | 743 | 80 | 10.7700 |
| UPI | 2157 | 217 | 10.0600 |

### By `weather`

| weather | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Rain | 770 | 113 | 14.6800 |
| Clear | 3230 | 314 | 9.7200 |

Rainy orders and Tier-2 city orders exhibit notably higher refund rates, consistent with the delivery-delay mechanism encoded in the synthetic data generator.
