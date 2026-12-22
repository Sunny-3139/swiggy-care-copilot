# API Request Log & Batch vs Real-Time Benchmark

## Server Start-Up Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8019
```

(Localhost only; not deployed externally. Interactive OpenAPI docs are available locally at `http://127.0.0.1:8019/docs` when running.)

## 1. Live `GET /health`

### Health check
- **Endpoint**: `GET /health`
- **HTTP Status**: `200` | **Latency**: `3.02 ms`

**Request**:
*(no request body)*

**Response**:
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```


## 2. Live `POST /predict-risk` (2 Valid + 1 Invalid)

### Valid request 1 (ORD000001-style)
- **Endpoint**: `POST /predict-risk`
- **HTTP Status**: `200` | **Latency**: `59.59 ms`

**Request**:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

**Response**:
```json
{
  "order_id": "ORD001627",
  "risk_probability": 0.253831,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

### Valid request 2 (ORD000266, very late)
- **Endpoint**: `POST /predict-risk`
- **HTTP Status**: `200` | **Latency**: `49.12 ms`

**Request**:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response**:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.86323,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

### Invalid request (negative value + bad weather)
- **Endpoint**: `POST /predict-risk`
- **HTTP Status**: `422` | **Latency**: `4.56 ms`

**Request**:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Snow",
  "items_count": 4,
  "order_value_inr": -500,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

**Response**:
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Input should be 'Clear' or 'Rain'",
      "input": "Snow",
      "ctx": {
        "expected": "'Clear' or 'Rain'"
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -500,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```


## 3. Live `POST /triage` (2 Valid + 1 Invalid)

### Valid request 1 (late delivery)
- **Endpoint**: `POST /triage`
- **HTTP Status**: `200` | **Latency**: `12936.00 ms`

**Request**:
```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```

**Response**:
```json
{
  "category": "late_delivery",
  "confidence": 0.991618
}
```

### Valid request 2 (payment failure)
- **Endpoint**: `POST /triage`
- **HTTP Status**: `200` | **Latency**: `23.85 ms`

**Request**:
```json
{
  "ticket_text": "money got debited from my UPI account but order was not confirmed"
}
```

**Response**:
```json
{
  "category": "payment_failure",
  "confidence": 0.990024
}
```

### Invalid request (blank ticket text)
- **Endpoint**: `POST /triage`
- **HTTP Status**: `422` | **Latency**: `3.33 ms`

**Request**:
```json
{
  "ticket_text": "   "
}
```

**Response**:
```json
{
  "detail": "ticket_text must not be blank or whitespace-only."
}
```


## 4. Live `POST /ask` (2 Valid + 1 Invalid)

### Valid request 1 (order ORD000266 compensation)
- **Endpoint**: `POST /ask`
- **HTTP Status**: `200` | **Latency**: `130.18 ms`

**Request**:
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo-live"
}
```

**Response**:
```json
{
  "session_id": "demo-live",
  "answer": "Order ORD000266 (Bengaluru, Gold, UPI): promised 30 min, actual 134 min, delay 104 minutes. Delay compensation under P01: INR 100. Predicted refund risk: 0.8632 (high risk). [P01]",
  "trace": [
    {
      "thought": "Detected valid order ID ORD000266 (class=wrong_or_missing_item, conf=0.54). Call get_order_details first to verify existence.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 exists. Check policy P01 late-delivery compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Also assess refund risk probability for ORD000266 using model_v2.pkl.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.86323,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

### Valid request 2 (policy question in same session)
- **Endpoint**: `POST /ask`
- **HTTP Status**: `200` | **Latency**: `93.89 ms`

**Request**:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-live"
}
```

**Response**:
```json
{
  "session_id": "demo-live",
  "answer": "P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID present (class=refund_status, conf=0.98). Search care policy handbook via search_policy.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "results": [
          {
            "chunk_id": "P02",
            "text": "P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.6697788445963616,
            "policy_ids": [
              "P02"
            ]
          },
          {
            "chunk_id": "P05",
            "text": "P05 - Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.32481674442337133,
            "policy_ids": [
              "P05"
            ]
          },
          {
            "chunk_id": "P01",
            "text": "P01 - Late Delivery Compensation: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.32033604729202064,
            "policy_ids": [
              "P01"
            ]
          }
        ]
      }
    }
  ]
}
```

### Invalid request (blank message)
- **Endpoint**: `POST /ask`
- **HTTP Status**: `422` | **Latency**: `5.80 ms`

**Request**:
```json
{
  "message": "   ",
  "session_id": "demo-live"
}
```

**Response**:
```json
{
  "detail": "message must not be blank or whitespace-only."
}
```


## 5. Batch vs Real-Time Inference Benchmark (`src/predict.py`)

| Mode | Orders Processed | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one` x 100 avg) | 100 | 3745.05 | 37.4505 |
| Batch (`predict_batch` over full CSV) | 4000 | 98.3700 | 0.0246 |

- **Batch per-order speedup**: **`1522.8x` faster** per order than repeated single-row `predict_one` calls, because feature encoding, segment lookup, and model scoring are vectorized once instead of paying per-call pandas DataFrame construction overhead.
- **Exact agreement verification (20 orders)**:
  - Max absolute difference **in memory** (`predict_batch` vs `predict_one`): **`0.00e+00`** (required `< 1e-9`).
  - Max absolute difference **after CSV write/reload**: **`8.33e-17`** (required `< 1e-6`).
- **Output file written**: `data/processed/orders_predictions.csv` (`4000` rows).

### Which Mode Fits Which Care Use Case?

Use **batch mode (`predict_batch`)** for scheduled operational jobs—such as a nightly or hourly sweep that scores all active orders to build a proactive outreach queue for high-refund-risk deliveries, or backtesting a new model threshold across historical orders—because vectorization delivers orders-of-magnitude higher throughput per order. Use **real-time mode (`predict_one` via `/predict-risk`, `/triage`, and `/ask`)** for interactive, single-event workflows—such as a live customer chat message entering the care assistant, instant ticket routing the second a complaint is filed, or checking one order's refund risk before a care executive approves or rejects a refund—where single-request latency matters more than aggregate throughput.
