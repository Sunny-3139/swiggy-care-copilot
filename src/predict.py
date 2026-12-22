"""Parts B & F: Model loading, single-order (real-time) and batch refund-risk prediction."""
from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import CUSTOMER_SEGMENTS_PATH, SEGMENTER_PATH, SEGMENT_FEATURES
from src.train import MODEL_METADATA_PATH, MODEL_V1_PATH, MODEL_V2_PATH, encode_model_features

# Updated to the cheapest test-set threshold from docs/modelling_report.md (cost: FP=INR 15, FN=INR 120)
RISK_THRESHOLD = 0.2

_MODEL_CACHE: dict[str, Any] = {}
_SEGMENT_MAP_CACHE: dict[str, int] | None = None
_METADATA_CACHE: dict[str, Any] | None = None
_SEGMENTER_CACHE: dict[str, Any] | None = None


def _get_metadata() -> dict[str, Any]:
    global _METADATA_CACHE
    if _METADATA_CACHE is None:
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            _METADATA_CACHE = json.load(f)
    return _METADATA_CACHE


def _get_segment_map() -> dict[str, int]:
    global _SEGMENT_MAP_CACHE
    if _SEGMENT_MAP_CACHE is None:
        seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        _SEGMENT_MAP_CACHE = dict(zip(seg_df["customer_id"], seg_df["segment"].astype(int)))
    return _SEGMENT_MAP_CACHE


def _get_segmenter() -> dict[str, Any]:
    global _SEGMENTER_CACHE
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(SEGMENTER_PATH)
    return _SEGMENTER_CACHE


def load_model(version: str = "v2") -> Any:
    """Load serialized model version ('v1' or 'v2') from models/."""
    key = version.lower().strip()
    if key in ("v1", "model_v1", "model_v1.pkl"):
        path = MODEL_V1_PATH
        cache_key = "v1"
    elif key in ("v2", "model_v2", "model_v2.pkl"):
        path = MODEL_V2_PATH
        cache_key = "v2"
    else:
        raise ValueError(f"Unsupported model version: {version!r}. Use 'v1' or 'v2'.")

    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = joblib.load(path)
    return _MODEL_CACHE[cache_key]


def _lookup_segment_series(df: pd.DataFrame) -> pd.Series:
    """Assign segment IDs via customer_segments.csv, falling back to segmenter.pkl if unseen."""
    seg_map = _get_segment_map()
    segments = df["customer_id"].map(seg_map)
    missing_mask = segments.isna()
    if missing_mask.any():
        bundle = _get_segmenter()
        scaler = bundle["scaler"]
        km = bundle["kmeans"]
        X_unseen = df.loc[missing_mask, SEGMENT_FEATURES].to_numpy(dtype=float)
        preds = km.predict(scaler.transform(X_unseen))
        segments.loc[missing_mask] = preds
    return segments.astype(int)


def _prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Transform cleaned orders DataFrame into the exact model feature matrix."""
    meta = _get_metadata()
    feats = build_features(df)
    feats["segment"] = _lookup_segment_series(df).to_numpy()
    X = encode_model_features(feats, chosen_k=int(meta["chosen_k"]))
    # Guarantee exact column order expected by the trained estimator
    return X[meta["feature_columns"]]


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund-risk probability for a single cleaned order dictionary."""
    model = load_model(version)
    df = pd.DataFrame([order_dict])
    X = _prepare_feature_matrix(df)
    proba = model.predict_proba(X)[0, 1]
    return float(proba)


def predict_batch(
    input_csv: str,
    output_csv: str | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """Predict refund-risk probabilities and flags for a CSV of cleaned orders.

    Returns a DataFrame with order_id, customer_id, risk_probability, and is_high_risk.
    Writes the result to output_csv when provided.
    """
    model = load_model(version)
    df = pd.read_csv(input_csv)
    X = _prepare_feature_matrix(df)
    probas = model.predict_proba(X)[:, 1].astype(np.float64)
    flags = probas >= RISK_THRESHOLD

    out_df = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "customer_id": df["customer_id"],
            "risk_probability": probas,
            "is_high_risk": flags,
        }
    )
    if output_csv:
        parent = os.path.dirname(output_csv)
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_df.to_csv(output_csv, index=False)
    return out_df
