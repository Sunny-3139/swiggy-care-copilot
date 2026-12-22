"""Part D: Prompt builder, deterministic local mock LLM, and grounded answer()."""
from __future__ import annotations

import os
import re
from typing import Any

from src.rag import retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
REFUSAL_TEXT = "No policy found for this question."

# Initial threshold — validated/tuned from real Part D scores in docs/rag_report.md
MIN_SCORE = 0.25


def _load_static_prompt() -> str:
    if os.path.exists(SYSTEM_PROMPT_PATH):
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    return (
        "## Goal\nAnswer using only the provided context.\n\n"
        "## Constraint\nCite the source tag in square brackets and stay under 80 words.\n\n"
        "## Format\n<grounded answer> [<SOURCE_TAG>]\n\n"
        "## Example\nQuestion: How long do UPI refunds take?\nAnswer: UPI refunds take 2 to 3 business days. [P02]"
    )


def build_prompt(
    query: str,
    chunks: list[dict[str, Any]],
    history: str = "",
) -> str:
    """Build a single structured prompt containing Goal, Context, Constraint, Format, Example."""
    static = _load_static_prompt()

    if not chunks:
        context_block = "[INSUFFICIENT] No policy chunk met the minimum relevance threshold."
    else:
        lines = []
        for ch in chunks:
            tag = ch.get("chunk_id") or ch.get("source") or "POLICY"
            text = str(ch.get("text", "")).strip()
            lines.append(f"[{tag}] {text}")
        context_block = "\n".join(lines)

    history_section = f"\n\n## Conversation History\n{history.strip()}" if history and history.strip() else ""

    return (
        f"{static}\n\n"
        f"## Context\n{context_block}"
        f"{history_section}\n\n"
        f"## User Question\n{query.strip()}"
    )


def _trim_to_words(text: str, max_words: int = 72) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."


def mock_llm(prompt: str) -> str:
    """Deterministic plain-Python mock LLM that answers strictly from the first Context chunk.

    Returns exact string 'No policy found for this question.' if Context is marked [INSUFFICIENT]
    or empty. Otherwise extracts the first context chunk, keeps it under 80 words, and ends with
    the source tag in square brackets (e.g. [P05] or [MEMORY]).
    """
    m = re.search(r"## Context\n(.*?)(?:\n\n## |\Z)", prompt, flags=re.DOTALL)
    if not m:
        return REFUSAL_TEXT

    context_raw = m.group(1).strip()
    if not context_raw or context_raw.startswith("[INSUFFICIENT]"):
        return REFUSAL_TEXT

    first_line = context_raw.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()
    if not body:
        return REFUSAL_TEXT

    body = _trim_to_words(body, max_words=70)
    # Remove any duplicate trailing tag already embedded in body
    body = re.sub(rf"\s*\[{re.escape(tag)}\]\s*$", "", body).strip()
    return f"{body} [{tag}]"


def answer(
    query: str,
    k: int = 3,
    min_score: float | None = None,
    store: dict[str, Any] | None = None,
) -> str:
    """Retrieve top-k policy chunks, enforce MIN_SCORE threshold, build prompt, and call mock_llm."""
    threshold = MIN_SCORE if min_score is None else min_score
    chunks = retrieve(query, k=k, store=store)
    if not chunks or chunks[0]["score"] < threshold:
        prompt = build_prompt(query, chunks=[], history="")
        return mock_llm(prompt)
    prompt = build_prompt(query, chunks=chunks, history="")
    return mock_llm(prompt)
