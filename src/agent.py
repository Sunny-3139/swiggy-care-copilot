"""Part E: Single-agent care copilot implementing Perceive -> Reason -> Act -> Observe."""
from __future__ import annotations

import re
from typing import Any

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

# Matches any ORD+digit token so English words like 'order' are never flagged as malformed IDs
_ANY_ORD_RE = re.compile(r"\bORD\d[A-Za-z0-9]*\b", flags=re.IGNORECASE)
_VALID_ORD_RE = re.compile(r"^ORD\d{6}$")

_LATENESS_COMP_KEYWORDS = re.compile(
    r"\b(late|delay|delayed|compensation|credit|arrive|arrived|wait|waiting|eta|minutes|hour)\b",
    flags=re.IGNORECASE,
)
_KEY_FACT_QUERY_RE = re.compile(
    r"\b(remind me|which order|what order|what is my name|my name|where am i from|who am i|what did i complain)\b",
    flags=re.IGNORECASE,
)
_RECALL_QUERY_RE = re.compile(
    r"\b(what did i ask|earlier|previously|before about|last time i asked)\b",
    flags=re.IGNORECASE,
)
_GREETING_INTRO_RE = re.compile(
    r"^\s*(?:hi|hello|hey)\b.*\b(?:i am|my name is)\b",
    flags=re.IGNORECASE,
)


def _extract_order_id(text: str) -> tuple[str | None, bool]:
    """Return (order_id_or_None, is_well_formed) for the first ORD token found."""
    m = _ANY_ORD_RE.search(text)
    if not m:
        return None, True
    raw = m.group(0).upper()
    return raw, bool(_VALID_ORD_RE.match(raw))


def _format_tool_observation_chunk(order_details: dict[str, Any], comp: dict[str, Any], risk: dict[str, Any]) -> dict[str, Any]:
    oid = order_details["order_id"]
    promised = order_details["promised_eta_min"]
    actual = order_details["actual_delivery_min"]
    delay = order_details["delay_min"]
    inr = comp["compensation_inr"]
    pol = comp["policy_id"]
    prob = risk["risk_probability"]
    flag = "high risk" if risk["is_high_risk"] else "low risk"
    text = (
        f"Order {oid} ({order_details['city']}, {order_details['membership_level']}, {order_details['payment_mode']}): "
        f"promised {promised} min, actual {actual} min, delay {delay} minutes. "
        f"Delay compensation under {pol}: INR {inr}. "
        f"Predicted refund risk: {prob:.4f} ({flag})."
    )
    return {"chunk_id": pol, "text": text}


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Run one turn of the Swiggy Care Copilot agent using Perceive -> Reason -> Act -> Observe."""
    mem = session if session is not None else Memory()
    trace: list[dict[str, Any]] = []
    tools_called: list[str] = []

    # ------------------------------------------------------------------
    # Stage 0: Guard empty / whitespace-only messages BEFORE modifying state
    # ------------------------------------------------------------------
    if not isinstance(message, str) or not message.strip():
        ans = "Please enter a non-empty message describing your order or policy question so I can help."
        trace.append(
            {
                "thought": "Input message is empty or whitespace-only. Refuse politely without calling any tool.",
                "action": "refuse",
                "action_input": {"reason": "empty_message"},
                "observation": {"status": "refused", "message": ans},
            }
        )
        return {
            "answer": ans,
            "trace": trace,
            "category": "invalid",
            "confidence": 0.0,
            "tools_called": [],
            "memory_source": None,
            "recalled_turns": [],
            "buffer_tokens": mem.buffer_view_stats()["view_tokens"],
            "buffer_dropped": mem.buffer_view_stats()["older_dropped"],
        }

    # ------------------------------------------------------------------
    # Stage 1: Perceive (classify text, extract order ID, record user turn)
    # ------------------------------------------------------------------
    clean_msg = message.strip()
    extracted_id, id_is_valid = _extract_order_id(clean_msg)
    category, confidence = classify_ticket(clean_msg)
    current_turn = mem.add_user_turn(clean_msg)

    perception = {
        "raw_text": clean_msg,
        "order_id": extracted_id,
        "order_id_valid": id_is_valid,
        "category": category,
        "confidence": round(confidence, 4),
        "turn": current_turn,
    }

    # ------------------------------------------------------------------
    # Stage 2: Reason (validate first, then apply explicit rule table)
    # ------------------------------------------------------------------
    # Check malformed order ID -> refuse with NO tool call
    if extracted_id is not None and not id_is_valid:
        ans = (
            f"I could not look up '{extracted_id}' because it is not a valid order ID. "
            "Order IDs must start with 'ORD' followed by exactly 6 digits (for example, ORD000266)."
        )
        trace.append(
            {
                "thought": f"Perceived malformed order ID '{extracted_id}'. Refuse politely without calling any tool.",
                "action": "refuse",
                "action_input": {"order_id": extracted_id, "reason": "malformed_order_id"},
                "observation": {"status": "refused", "perception": perception},
            }
        )
        mem.add_ai_turn(ans)
        bstats = mem.buffer_view_stats()
        return {
            "answer": ans,
            "trace": trace,
            "category": category,
            "confidence": confidence,
            "tools_called": [],
            "memory_source": None,
            "recalled_turns": [],
            "buffer_tokens": bstats["view_tokens"],
            "buffer_dropped": bstats["older_dropped"],
        }

    # Determine which path applies
    remembered_order = mem.get_fact("last_order_id", None)
    is_recall_q = bool(_RECALL_QUERY_RE.search(clean_msg))
    is_key_fact_q = bool(_KEY_FACT_QUERY_RE.search(clean_msg))
    is_greeting = bool(_GREETING_INTRO_RE.search(clean_msg)) and extracted_id is None
    needs_lateness_memory = (
        extracted_id is None
        and remembered_order is not None
        and bool(_LATENESS_COMP_KEYWORDS.search(clean_msg))
        and not is_recall_q
        and not is_key_fact_q
    )

    recalled_turns: list[dict[str, Any]] = []
    memory_source: str | None = None
    context_chunks: list[dict[str, Any]] = []
    target_order_id = extracted_id if extracted_id is not None else (remembered_order if needs_lateness_memory else None)

    # Rule A: Vector-memory recall question
    if is_recall_q:
        memory_source = "vector_memory"
        recalled_turns = mem.recall(clean_msg, k=2, exclude_turn=current_turn)
        if recalled_turns:
            best = recalled_turns[0]
            mem_text = (
                f"Earlier in turn {best['turn']} (similarity {best['score']:.4f}), you asked: "
                f"\"{best['text']}\""
            )
            context_chunks = [{"chunk_id": "MEMORY", "text": mem_text}]
            thought = (
                f"User is asking about an earlier turn. Query vector memory (excluding turn {current_turn}) "
                f"and place top recalled turn (turn {best['turn']}) first as [MEMORY]."
            )
        else:
            context_chunks = [{"chunk_id": "MEMORY", "text": "No earlier matching turn was found in memory."}]
            thought = "User asked about an earlier turn, but no prior turns exist in vector memory."
        trace.append(
            {
                "thought": thought,
                "action": "memory_recall",
                "action_input": {"query": clean_msg, "k": 2, "exclude_turn": current_turn},
                "observation": {"recalled_turns": recalled_turns},
            }
        )

    # Rule B: Key-facts memory question
    elif is_key_fact_q:
        memory_source = "key_facts"
        name = mem.get_fact("customer_name", "unknown")
        city = mem.get_fact("city", "unknown")
        last_oid = mem.get_fact("last_order_id", "none")
        mem_text = (
            f"Your name is {name}, you are from {city}, "
            f"and the order you complained about is {last_oid}."
        )
        context_chunks = [{"chunk_id": "MEMORY", "text": mem_text}]
        trace.append(
            {
                "thought": "User asked to recall personal/order key facts. Read from key_facts using .get() and place first as [MEMORY].",
                "action": "read_key_facts",
                "action_input": {"keys": ["customer_name", "city", "last_order_id"]},
                "observation": {"customer_name": name, "city": city, "last_order_id": last_oid},
            }
        )

    # Rule C: Greeting / introduction storing key facts
    elif is_greeting:
        memory_source = "key_facts"
        name = mem.get_fact("customer_name", None)
        city = mem.get_fact("city", None)
        if name and city:
            greet = f"Hi {name} from {city}! How can I help with your Swiggy order or a policy question today?"
        elif name:
            greet = f"Hi {name}! How can I help with your Swiggy order or a policy question today?"
        else:
            greet = "Hi! How can I help with your Swiggy order or a policy question today?"
        context_chunks = [{"chunk_id": "MEMORY", "text": greet}]
        trace.append(
            {
                "thought": "Detected greeting/introduction. Saved extracted name/city to key_facts; no external tool call required.",
                "action": "greet_and_store_facts",
                "action_input": {"customer_name": name, "city": city},
                "observation": {"stored_facts": dict(mem.key_facts)},
            }
        )

    # Rule D: Well-formed order ID (explicit or remembered for lateness/compensation)
    elif target_order_id is not None:
        if extracted_id is None and remembered_order is not None:
            memory_source = "key_facts"
        thought_lookup = (
            f"Detected valid order ID {target_order_id}"
            + (" (recalled from key_facts)" if extracted_id is None else "")
            + f" (class={category}, conf={confidence:.2f}). Call get_order_details first to verify existence."
        )
        details = get_order_details(target_order_id)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": thought_lookup,
                "action": "get_order_details",
                "action_input": {"order_id": target_order_id},
                "observation": details,
            }
        )

        # If order not found -> STOP immediately, call NO other tool, polite refusal!
        if "error" in details:
            ans = (
                f"I'm sorry, I could not find order {target_order_id} in our records. "
                "Please double-check the 6-digit order number and try again."
            )
            mem.add_ai_turn(ans)
            bstats = mem.buffer_view_stats()
            return {
                "answer": ans,
                "trace": trace,
                "category": category,
                "confidence": confidence,
                "tools_called": tools_called,
                "memory_source": memory_source,
                "recalled_turns": recalled_turns,
                "buffer_tokens": bstats["view_tokens"],
                "buffer_dropped": bstats["older_dropped"],
            }

        # Order exists -> call check_delay_compensation and predict_refund_risk
        comp = check_delay_compensation(target_order_id)
        tools_called.append("check_delay_compensation")
        trace.append(
            {
                "thought": f"Order {target_order_id} exists. Check policy P01 late-delivery compensation.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": target_order_id},
                "observation": comp,
            }
        )

        risk = predict_refund_risk(target_order_id)
        tools_called.append("predict_refund_risk")
        trace.append(
            {
                "thought": f"Also assess refund risk probability for {target_order_id} using model_v2.pkl.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": target_order_id},
                "observation": risk,
            }
        )

        context_chunks = [_format_tool_observation_chunk(details, comp, risk)]

    # Rule E: Policy / general care question -> search_policy
    else:
        recalled_turns = mem.recall(clean_msg, k=2, exclude_turn=current_turn)
        pol_res = search_policy(clean_msg)
        tools_called.append("search_policy")
        results = pol_res.get("results", [])
        trace.append(
            {
                "thought": f"No order ID present (class={category}, conf={confidence:.2f}). Search care policy handbook via search_policy.",
                "action": "search_policy",
                "action_input": {"query": clean_msg},
                "observation": {"results": results},
            }
        )
        if results and results[0]["score"] >= MIN_SCORE:
            context_chunks = results
        else:
            context_chunks = []

    # ------------------------------------------------------------------
    # Stage 4: Observe (build prompt with context + memory, call mock_llm)
    # ------------------------------------------------------------------
    history_text = mem.format_history_text()
    if recalled_turns and not is_recall_q:
        rec_summary = "; ".join(
            f"turn {r['turn']} ({r['score']:.3f}): {r['text']}" for r in recalled_turns
        )
        history_text = f"{history_text}\nRecalled turns: {rec_summary}"

    prompt = build_prompt(clean_msg, chunks=context_chunks, history=history_text)
    ans = mock_llm(prompt)

    mem.add_ai_turn(ans)
    bstats = mem.buffer_view_stats()

    return {
        "answer": ans,
        "trace": trace,
        "category": category,
        "confidence": confidence,
        "tools_called": tools_called,
        "memory_source": memory_source,
        "recalled_turns": recalled_turns,
        "buffer_tokens": bstats["view_tokens"],
        "buffer_dropped": bstats["older_dropped"],
    }
