"""Part E: Session Memory with conversation buffer, key facts, vector recall, and context guard."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.rag import cosine_sim
from src.text import encode_texts

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(
    r"\b(?:my name is|i am)\s+([A-Z][a-zA-Z]+)(?:\s+from\b|[.,!?\s]|$)",
    flags=re.IGNORECASE,
)
_CITY_RE = re.compile(
    r"\bfrom\s+([A-Z][a-zA-Z]+)(?:[.,!?\s]|$)",
    flags=re.IGNORECASE,
)
_ORDER_ID_RE = re.compile(r"\bORD\d{6}\b", flags=re.IGNORECASE)


def _approx_tokens(text: str) -> int:
    return len(text.split())


class Memory:
    """Three-part conversation memory for one care-assistant session."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, Any] = {}
        self.vector_store: list[dict[str, Any]] = []
        self.user_turn_count: int = 0

    def update_key_facts(self, user_text: str) -> None:
        """Extract customer name, city, and last valid order ID from a user turn."""
        nm = _NAME_RE.search(user_text)
        if nm:
            candidate = nm.group(1).strip()
            # Avoid capturing common non-name words like "very", "waiting", "locked", etc.
            if candidate.lower() not in {
                "very",
                "waiting",
                "checking",
                "asking",
                "not",
                "getting",
                "unable",
                "trying",
                "sure",
                "here",
            }:
                self.key_facts["customer_name"] = candidate.capitalize()

        cm = _CITY_RE.search(user_text)
        if cm:
            candidate_city = cm.group(1).strip()
            if candidate_city.lower() not in {"my", "the", "a", "an", "yesterday", "last"}:
                self.key_facts["city"] = candidate_city.capitalize()

        om = _ORDER_ID_RE.search(user_text)
        if om:
            self.key_facts["last_order_id"] = om.group(0).upper()

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, key_facts, and vector memory; return 1-based turn number."""
        self.user_turn_count += 1
        turn_no = self.user_turn_count
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)

        emb = encode_texts([text])[0]
        self.vector_store.append(
            {
                "turn": turn_no,
                "text": text,
                "embedding": np.asarray(emb, dtype=np.float32),
            }
        )
        return turn_no

    def add_ai_turn(self, text: str) -> None:
        """Record an AI turn in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Safely read a key fact using dict.get()."""
        return self.key_facts.get(key, default)

    def recall(
        self,
        query: str,
        k: int = 2,
        exclude_turn: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the k most similar past user turns by cosine similarity."""
        candidates = [
            item
            for item in self.vector_store
            if exclude_turn is None or item["turn"] != exclude_turn
        ]
        if not candidates:
            return []
        q_emb = encode_texts([query])[0]
        scored = []
        for item in candidates:
            score = cosine_sim(q_emb, item["embedding"])
            scored.append(
                {
                    "turn": int(item["turn"]),
                    "text": str(item["text"]),
                    "score": float(score),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self, max_tokens: int | None = None) -> list[dict[str, str]]:
        """Return the most recent buffer turns fitting within max_tokens words."""
        limit = self.max_context_tokens if max_tokens is None else max_tokens
        selected: list[dict[str, str]] = []
        used = 0
        for turn in reversed(self.buffer):
            t_len = _approx_tokens(turn["text"])
            if used + t_len > limit:
                break
            selected.append(turn)
            used += t_len
        selected.reverse()
        return selected

    def buffer_view_stats(self, max_tokens: int | None = None) -> dict[str, Any]:
        """Return buffer-view window, approximated token count, and whether older turns dropped."""
        view = self.history_for_prompt(max_tokens=max_tokens)
        view_tokens = sum(_approx_tokens(t["text"]) for t in view)
        total_turns = len(self.buffer)
        dropped = total_turns - len(view)
        return {
            "view": view,
            "view_tokens": int(view_tokens),
            "view_turns": len(view),
            "total_turns": total_turns,
            "dropped_count": int(dropped),
            "older_dropped": bool(dropped > 0),
        }

    def format_history_text(self) -> str:
        """Format key facts and bounded buffer view for prompt inclusion."""
        facts_str = (
            f"Key facts: name={self.get_fact('customer_name', 'unknown')}, "
            f"city={self.get_fact('city', 'unknown')}, "
            f"last_order_id={self.get_fact('last_order_id', 'none')}"
        )
        view = self.history_for_prompt()
        lines = [facts_str]
        for turn in view:
            lines.append(f"{turn['role']}: {turn['text']}")
        return "\n".join(lines)
