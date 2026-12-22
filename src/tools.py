"""Part E: Four plain-Python care agent tools returning structured dictionaries."""
from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

from src.data import CLEAN_ORDERS_PATH
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
_ORDERS_CACHE: pd.DataFrame | None = None


def _get_orders_df() -> pd.DataFrame:
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        if not os.path.exists(CLEAN_ORDERS_PATH):
            raise FileNotFoundError(f"Missing {CLEAN_ORDERS_PATH}; run python -m src.data first.")
        _ORDERS_CACHE = pd.read_csv(CLEAN_ORDERS_PATH)
    return _ORDERS_CACHE


def _validate_order_id(order_id: str) -> str | None:
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.match(order_id.strip()):
        return f"Malformed order ID '{order_id}'. Expected format 'ORD' followed by exactly 6 digits (e.g. ORD000266)."
    return None


def _lookup_order_row(order_id: str) -> tuple[pd.Series | None, str | None]:
    err = _validate_order_id(order_id)
    if err:
        return None, err
    df = _get_orders_df()
    match = df[df["order_id"] == order_id.strip()]
    if match.empty:
        return None, f"Order '{order_id.strip()}' was not found."
    return match.iloc[0], None


def get_order_details(order_id: str) -> dict[str, Any]:
    """Look up an order in data/processed/orders_clean.csv and return key operational fields.

    Returns {'error': ...} when order_id is malformed or not found.
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return {"error": err}
    assert row is not None
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply policy P01 late-delivery compensation rules to the given order.

    delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.
    Returns {'error': ...} when order_id is malformed or not found.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0
    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Predict refund-risk probability for an order using Part A features and model_v2.pkl.

    Returns {'error': ...} when order_id is malformed or not found.
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return {"error": err}
    assert row is not None
    order_dict = row.drop(labels=["refund_requested"]).to_dict()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": round(float(prob), 6),
        "risk_threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve the top-3 relevant policy handbook sections using Part D RAG retrieval."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy query must be a non-empty string."}
    results = retrieve(query.strip(), k=3)
    return {"query": query.strip(), "results": results}
