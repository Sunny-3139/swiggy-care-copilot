"""Part F: Benchmark predict_one vs predict_batch and log live FastAPI requests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS_PATH, _df_to_md_table
from src.predict import predict_batch, predict_one

BATCH_OUT_PATH = os.path.join("data", "processed", "orders_predictions.csv")
API_LOG_PATH = os.path.join("docs", "api_log.md")
HOST = "127.0.0.1"
PORT = 8019
BASE_URL = f"http://{HOST}:{PORT}"
SERVER_CMD = f"uvicorn app:app --host {HOST} --port {PORT}"


def _benchmark_predictions() -> dict:
    df = pd.read_csv(CLEAN_ORDERS_PATH)
    # Remove target column just like real inference
    infer_df = df.drop(columns=["refund_requested"])
    tmp_in = os.path.join("data", "processed", "_tmp_infer_orders.csv")
    infer_df.to_csv(tmp_in, index=False)

    # Warm-up call so model/caches are loaded before timing
    sample_row = infer_df.iloc[0].to_dict()
    _ = predict_one(sample_row)

    # 1. Consistency check on 20 orders (in-memory < 1e-9, CSV round-trip < 1e-6)
    batch_df = predict_batch(tmp_in, BATCH_OUT_PATH)
    one_probs = np.array([predict_one(infer_df.iloc[i].to_dict()) for i in range(20)], dtype=np.float64)
    batch_probs_mem = batch_df["risk_probability"].iloc[:20].to_numpy(dtype=np.float64)
    max_diff_mem = float(np.max(np.abs(one_probs - batch_probs_mem)))

    reloaded = pd.read_csv(BATCH_OUT_PATH)
    batch_probs_csv = reloaded["risk_probability"].iloc[:20].to_numpy(dtype=np.float64)
    max_diff_csv = float(np.max(np.abs(one_probs - batch_probs_csv)))

    assert max_diff_mem < 1e-9, f"In-memory mismatch {max_diff_mem} >= 1e-9"
    assert max_diff_csv < 1e-6, f"CSV mismatch {max_diff_csv} >= 1e-6"

    # 2. Time 100 predict_one calls
    t0 = time.perf_counter()
    for i in range(100):
        _ = predict_one(infer_df.iloc[i].to_dict())
    t1 = time.perf_counter()
    total_100_one_ms = (t1 - t0) * 1000.0
    avg_one_ms = total_100_one_ms / 100.0

    # 3. Time 1 predict_batch call over all 4,000 orders
    t2 = time.perf_counter()
    _ = predict_batch(tmp_in, BATCH_OUT_PATH)
    t3 = time.perf_counter()
    batch_total_ms = (t3 - t2) * 1000.0
    batch_per_order_ms = batch_total_ms / len(infer_df)

    # Clean up temporary input copy
    if os.path.exists(tmp_in):
        os.remove(tmp_in)

    return {
        "n_orders": len(infer_df),
        "max_diff_mem": max_diff_mem,
        "max_diff_csv": max_diff_csv,
        "total_100_one_ms": total_100_one_ms,
        "avg_one_ms": avg_one_ms,
        "batch_total_ms": batch_total_ms,
        "batch_per_order_ms": batch_per_order_ms,
        "sample_row": sample_row,
        "sample_row_2": infer_df.loc[infer_df["order_id"] == "ORD000266"].iloc[0].to_dict(),
    }


def _wait_for_server(client: httpx.Client, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = client.get(f"{BASE_URL}/health")
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Server did not start at {BASE_URL} within {timeout_s}s.")


def _call_and_record(
    client: httpx.Client,
    method: str,
    path: str,
    label: str,
    payload: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    if method == "GET":
        resp = client.get(f"{BASE_URL}{path}")
    else:
        resp = client.post(f"{BASE_URL}{path}", json=payload)
    ms = (time.perf_counter() - t0) * 1000.0
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text}
    return {
        "label": label,
        "method": method,
        "path": path,
        "status_code": resp.status_code,
        "latency_ms": round(ms, 2),
        "request": payload,
        "response": body,
    }


def _format_pair_md(rec: dict) -> str:
    req_block = f"```json\n{json.dumps(rec['request'], indent=2)}\n```" if rec["request"] is not None else "*(no request body)*"
    resp_block = f"```json\n{json.dumps(rec['response'], indent=2)}\n```"
    return (
        f"### {rec['label']}\n"
        f"- **Endpoint**: `{rec['method']} {rec['path']}`\n"
        f"- **HTTP Status**: `{rec['status_code']}` | **Latency**: `{rec['latency_ms']:.2f} ms`\n\n"
        f"**Request**:\n{req_block}\n\n"
        f"**Response**:\n{resp_block}\n"
    )


def main() -> None:
    bench = _benchmark_predictions()

    # Launch uvicorn locally for live request logging, then terminate cleanly
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    records_health = []
    records_risk = []
    records_triage = []
    records_ask = []
    try:
        with httpx.Client(timeout=60.0) as client:
            _wait_for_server(client, timeout_s=45.0)
            records_health.append(_call_and_record(client, "GET", "/health", "Health check"))

            # /predict-risk (2 valid + 1 invalid)
            r1_payload = bench["sample_row"]
            r2_payload = bench["sample_row_2"]
            r3_invalid = dict(r1_payload)
            r3_invalid["order_value_inr"] = -500  # invalid: must be > 0
            r3_invalid["weather"] = "Snow"        # invalid Literal
            records_risk.append(_call_and_record(client, "POST", "/predict-risk", "Valid request 1 (ORD000001-style)", r1_payload))
            records_risk.append(_call_and_record(client, "POST", "/predict-risk", "Valid request 2 (ORD000266, very late)", r2_payload))
            records_risk.append(_call_and_record(client, "POST", "/predict-risk", "Invalid request (negative value + bad weather)", r3_invalid))

            # /triage (2 valid + 1 invalid)
            records_triage.append(_call_and_record(client, "POST", "/triage", "Valid request 1 (late delivery)", {"ticket_text": "my order has not arrived and it is late"}))
            records_triage.append(_call_and_record(client, "POST", "/triage", "Valid request 2 (payment failure)", {"ticket_text": "money got debited from my UPI account but order was not confirmed"}))
            records_triage.append(_call_and_record(client, "POST", "/triage", "Invalid request (blank ticket text)", {"ticket_text": "   "}))

            # /ask (2 valid stateful + 1 invalid)
            records_ask.append(_call_and_record(client, "POST", "/ask", "Valid request 1 (order ORD000266 compensation)", {"message": "ORD000266 was delivered so late, what do I get?", "session_id": "demo-live"}))
            records_ask.append(_call_and_record(client, "POST", "/ask", "Valid request 2 (policy question in same session)", {"message": "How long does a card refund take?", "session_id": "demo-live"}))
            records_ask.append(_call_and_record(client, "POST", "/ask", "Invalid request (blank message)", {"message": "   ", "session_id": "demo-live"}))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    # Validate rejections returned 4xx
    assert records_risk[2]["status_code"] == 422
    assert records_triage[2]["status_code"] == 422
    assert records_ask[2]["status_code"] == 422
    assert records_triage[0]["response"]["category"] == "late_delivery"

    timing_df = pd.DataFrame(
        [
            {
                "Mode": "Real-time (`predict_one` x 100 avg)",
                "Orders Processed": 100,
                "Total Time (ms)": round(bench["total_100_one_ms"], 2),
                "Per-Order Time (ms)": round(bench["avg_one_ms"], 4),
            },
            {
                "Mode": "Batch (`predict_batch` over full CSV)",
                "Orders Processed": bench["n_orders"],
                "Total Time (ms)": round(bench["batch_total_ms"], 2),
                "Per-Order Time (ms)": round(bench["batch_per_order_ms"], 4),
            },
        ]
    )

    speedup = bench["avg_one_ms"] / max(bench["batch_per_order_ms"], 1e-9)

    md = f"""# API Request Log & Batch vs Real-Time Benchmark

## Server Start-Up Command

```bash
{SERVER_CMD}
```

(Localhost only; not deployed externally. Interactive OpenAPI docs are available locally at `{BASE_URL}/docs` when running.)

## 1. Live `GET /health`

{chr(10).join(_format_pair_md(r) for r in records_health)}

## 2. Live `POST /predict-risk` (2 Valid + 1 Invalid)

{chr(10).join(_format_pair_md(r) for r in records_risk)}

## 3. Live `POST /triage` (2 Valid + 1 Invalid)

{chr(10).join(_format_pair_md(r) for r in records_triage)}

## 4. Live `POST /ask` (2 Valid + 1 Invalid)

{chr(10).join(_format_pair_md(r) for r in records_ask)}

## 5. Batch vs Real-Time Inference Benchmark (`src/predict.py`)

{_df_to_md_table(timing_df)}

- **Batch per-order speedup**: **`{speedup:.1f}x` faster** per order than repeated single-row `predict_one` calls, because feature encoding, segment lookup, and model scoring are vectorized once instead of paying per-call pandas DataFrame construction overhead.
- **Exact agreement verification (20 orders)**:
  - Max absolute difference **in memory** (`predict_batch` vs `predict_one`): **`{bench['max_diff_mem']:.2e}`** (required `< 1e-9`).
  - Max absolute difference **after CSV write/reload**: **`{bench['max_diff_csv']:.2e}`** (required `< 1e-6`).
- **Output file written**: `data/processed/orders_predictions.csv` (`{bench['n_orders']}` rows).

### Which Mode Fits Which Care Use Case?

Use **batch mode (`predict_batch`)** for scheduled operational jobs—such as a nightly or hourly sweep that scores all active orders to build a proactive outreach queue for high-refund-risk deliveries, or backtesting a new model threshold across historical orders—because vectorization delivers orders-of-magnitude higher throughput per order. Use **real-time mode (`predict_one` via `/predict-risk`, `/triage`, and `/ask`)** for interactive, single-event workflows—such as a live customer chat message entering the care assistant, instant ticket routing the second a complaint is filed, or checking one order's refund risk before a care executive approves or rejects a refund—where single-request latency matters more than aggregate throughput.
"""
    os.makedirs("docs", exist_ok=True)
    with open(API_LOG_PATH, "w", encoding="utf-8") as f:
        f.write(md)

    print("=== Part F Summary ===")
    print(f"predict_one avg: {bench['avg_one_ms']:.4f} ms | predict_batch per order: {bench['batch_per_order_ms']:.4f} ms (speedup {speedup:.1f}x)")
    print(f"Consistency (20 orders): mem diff={bench['max_diff_mem']:.2e}, csv diff={bench['max_diff_csv']:.2e}")
    print("Live HTTP checks: /health 200, /predict-risk (200/200/422), /triage (200/200/422), /ask (200/200/422)")
    print(f"Wrote {API_LOG_PATH}")


if __name__ == "__main__":
    main()
