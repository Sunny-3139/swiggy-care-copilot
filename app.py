"""Part F: FastAPI serving layer for Swiggy Care Copilot."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Serve refund-risk predictions, ticket triage, and the grounded care agent.",
    version="1.0.0",
)

# In-memory session store: one Memory instance per session_id
SESSIONS: dict[str, Memory] = {}


class HealthResponse(BaseModel):
    status: str
    model_version: str
    risk_threshold: float


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1, examples=["ORD000266"])
    customer_id: str = Field(..., min_length=1, examples=["C0123"])
    order_date: str = Field(..., description="YYYY-MM-DD or DD-MM-YYYY", examples=["2026-03-15"])
    order_hour: int = Field(..., ge=0, le=23, examples=[20])
    city: str = Field(..., min_length=1, examples=["Pune"])
    city_tier: Literal["Metro", "Tier-2"] = Field(..., examples=["Metro"])
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ] = Field(..., examples=["Biryani"])
    membership_level: Literal["Basic", "Silver", "Gold"] = Field(..., examples=["Gold"])
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"] = Field(..., examples=["UPI"])
    weather: Literal["Clear", "Rain"] = Field(..., examples=["Rain"])
    items_count: int = Field(..., ge=1, examples=[3])
    order_value_inr: float = Field(..., gt=0, examples=[420])
    delivery_distance_km: float = Field(..., ge=0.0, le=15.0, examples=[5.2])
    promised_eta_min: int = Field(..., gt=0, examples=[35])
    actual_delivery_min: int = Field(..., gt=0, examples=[78])
    restaurant_rating: float = Field(..., ge=1.0, le=5.0, examples=[3.8])
    customer_age: float = Field(..., ge=18, le=100, examples=[29])
    customer_tenure_days: int = Field(..., ge=0, examples=[400])
    orders_last_90d: int = Field(..., ge=0, examples=[12])
    avg_order_value_inr: float = Field(..., gt=0, examples=[350])
    is_high_value_order: bool = Field(default=False, examples=[False])


class OrderRiskResponse(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1, examples=["my order is very late, rider is stuck"])


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, examples=["ORD000266 was delivered late, what do I get?"])
    session_id: str = Field(..., min_length=1, examples=["session-1"])


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: list[dict[str, Any]]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service status, active model version, and serving threshold."""
    load_model(MODEL_VERSION)
    return HealthResponse(
        status="ok",
        model_version=MODEL_VERSION,
        risk_threshold=float(RISK_THRESHOLD),
    )


@app.post("/predict-risk", response_model=OrderRiskResponse)
def predict_risk_endpoint(payload: OrderRiskRequest) -> OrderRiskResponse:
    """Return real-time refund-risk probability and threshold flag for a single order."""
    try:
        prob = predict_one(payload.model_dump(), version=MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return OrderRiskResponse(
        order_id=payload.order_id,
        risk_probability=round(float(prob), 6),
        risk_threshold=float(RISK_THRESHOLD),
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage_endpoint(payload: TriageRequest) -> TriageResponse:
    """Classify an incoming care ticket into one of six support queues."""
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=422, detail="ticket_text must not be blank or whitespace-only.")
    try:
        category, confidence = classify_ticket(payload.ticket_text)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TriageResponse(category=category, confidence=round(float(confidence), 6))


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(payload: AskRequest) -> AskResponse:
    """Run one turn of the Swiggy Care Copilot agent with persistent session memory."""
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="message must not be blank or whitespace-only.")
    if not payload.session_id.strip():
        raise HTTPException(status_code=422, detail="session_id must not be blank.")
    sid = payload.session_id.strip()
    if sid not in SESSIONS:
        SESSIONS[sid] = Memory()
    result = run_agent(payload.message, SESSIONS[sid])
    return AskResponse(
        session_id=sid,
        answer=result["answer"],
        trace=result["trace"],
    )
