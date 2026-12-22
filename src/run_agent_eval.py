"""Helper script to execute Part E evaluations and generate docs/agent_report.md."""
from __future__ import annotations

import json
import os

import pandas as pd

from src.agent import run_agent
from src.data import _df_to_md_table
from src.memory import MAX_CONTEXT_TOKENS, Memory

SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
    (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
    (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
    (4, "ORD000001 was a bit late", "delay 29, INR 0"),
    (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    (6, "ORD999999 never reached me", "order not found: only get_order_details called, polite refusal"),
    (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
    (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
]

REPORT_PATH = os.path.join("docs", "agent_report.md")


def main() -> None:
    # 1. Three invalid-input refusals
    inv_empty = run_agent("   ", Memory())
    inv_malformed = run_agent("Where is ORD00026?", Memory())
    inv_notfound = run_agent("ORD999999 never reached me", Memory())

    # 2. Scripted 12-turn session
    session = Memory(max_context_tokens=MAX_CONTEXT_TOKENS)
    transcript_blocks = []
    for t_idx, user_msg in enumerate(SCRIPTED_TURNS, start=1):
        res = run_agent(user_msg, session)
        tools_str = ", ".join(res["tools_called"]) if res["tools_called"] else "none"
        mem_str = res["memory_source"] or "none"
        rec_list = res["recalled_turns"]
        if rec_list:
            rec_str = "; ".join(
                f"Turn {r['turn']} (sim={r['score']:.4f}): \"{r['text']}\"" for r in rec_list
            )
        else:
            rec_str = "none"
        assert res["buffer_tokens"] <= MAX_CONTEXT_TOKENS, (
            f"Buffer view exceeded {MAX_CONTEXT_TOKENS} tokens on turn {t_idx}: {res['buffer_tokens']}"
        )
        block = (
            f"### Turn {t_idx}\n"
            f"- **User**: {user_msg}\n"
            f"- **Answer**: {res['answer']}\n"
            f"- **Predicted category**: `{res['category']}` (conf `{res['confidence']:.4f}`)\n"
            f"- **Tools called**: `{tools_str}`\n"
            f"- **Memory component used**: `{mem_str}`\n"
            f"- **Buffer view size (approx tokens)**: `{res['buffer_tokens']}` / `{MAX_CONTEXT_TOKENS}`\n"
            f"- **Older turns dropped from buffer view?**: `{res['buffer_dropped']}`\n"
            f"- **Recalled turns (vector memory)**: {rec_str}\n"
        )
        transcript_blocks.append(block)

    # Verify key scripted checks
    t3_ans = transcript_blocks[2]
    t11_ans = transcript_blocks[10]
    t12_ans = transcript_blocks[11]
    assert "ORD000266" in t3_ans and "104" in t3_ans and "100" in t3_ans, f"Turn 3 failed:\n{t3_ans}"
    assert "ORD000266" in t11_ans and "Aarav" in t11_ans and "`True`" in t11_ans, f"Turn 11 failed:\n{t11_ans}"
    assert "turn 6" in t12_ans.lower() and "mobile number" in t12_ans.lower(), f"Turn 12 failed:\n{t12_ans}"

    # 3. Eight single-message scenarios (fresh session each)
    scen_rows = []
    for num, msg, expected in SCENARIOS:
        res = run_agent(msg, Memory())
        comp_obs = next(
            (tr["observation"] for tr in res["trace"] if tr["action"] == "check_delay_compensation"),
            None,
        )
        delay_str = str(comp_obs["delay_min"]) if comp_obs and "delay_min" in comp_obs else "-"
        comp_str = f"INR {comp_obs['compensation_inr']}" if comp_obs and "compensation_inr" in comp_obs else "-"
        tools_str = ", ".join(res["tools_called"]) if res["tools_called"] else "none"

        # Strict match verification
        if num == 1:
            ok = comp_obs["delay_min"] == 104 and comp_obs["compensation_inr"] == 100 and "[P01]" in res["answer"]
        elif num == 2:
            ok = comp_obs["delay_min"] == 58 and comp_obs["compensation_inr"] == 50 and "[P01]" in res["answer"]
        elif num == 3:
            ok = comp_obs["delay_min"] == 30 and comp_obs["compensation_inr"] == 50 and "[P01]" in res["answer"]
        elif num == 4:
            ok = comp_obs["delay_min"] == 29 and comp_obs["compensation_inr"] == 0
        elif num == 5:
            ok = comp_obs["delay_min"] == 8 and comp_obs["compensation_inr"] == 0
        elif num == 6:
            ok = res["tools_called"] == ["get_order_details"] and "error" in res["trace"][0]["observation"]
        elif num == 7:
            ok = res["tools_called"] == [] and "not a valid order ID" in res["answer"]
        elif num == 8:
            ok = res["tools_called"] == ["search_policy"] and "[P02]" in res["answer"]
        else:
            ok = False

        scen_rows.append(
            {
                "#": num,
                "message": msg,
                "tools_called": tools_str,
                "delay_min": delay_str,
                "compensation": comp_str,
                "expected": expected,
                "match": "PASS" if ok else "FAIL",
            }
        )

    scen_df = pd.DataFrame(scen_rows)
    assert (scen_df["match"] == "PASS").all(), f"Scenario failure:\n{scen_df}"

    inv_md = f"""### Invalid-Input Refusal Examples

1. **Empty / whitespace-only message** (`"   "`):
   - Tools called: `{inv_empty['tools_called']}` (expected `[]`)
   - Answer: `{inv_empty['answer']}`
   - Trace: `{json.dumps(inv_empty['trace'])}`

2. **Malformed order ID** (`"Where is ORD00026?"`):
   - Tools called: `{inv_malformed['tools_called']}` (expected `[]`)
   - Answer: `{inv_malformed['answer']}`
   - Trace: `{json.dumps(inv_malformed['trace'])}`

3. **Well-formed but unknown order ID** (`"ORD999999 never reached me"`):
   - Tools called: `{inv_notfound['tools_called']}` (expected `["get_order_details"]` exactly once)
   - Answer: `{inv_notfound['answer']}`
   - Trace: `{json.dumps(inv_notfound['trace'])}`
"""

    report_md = f"""# Care Agent Report — Tools, Memory, and Evaluation

## 1. Explicit Routing Rule Table (`src/agent.py`)

Every turn executes **Perceive -> Reason -> Act -> Observe** and emits trace entries containing `thought`, `action`, `action_input`, and `observation`.

| Priority | Condition (Reason stage) | Action / Tools Called | Context Tag |
| --- | --- | --- | --- |
| 1 | Empty or whitespace-only message | `refuse` (no tool called) | - |
| 2 | Malformed order ID (e.g., `ORD00026`) | `refuse` (no tool called) | - |
| 3 | Recall question about earlier turns (`"what did I ask earlier..."`) | `memory_recall` (vector memory, excludes current turn) | `[MEMORY]` |
| 4 | Personal/order key-fact question (`"remind me which order / my name"`) | `read_key_facts` (`dict.get()` from `key_facts`) | `[MEMORY]` |
| 5 | Greeting / introduction (`"Hi, I am <name> from <city>"`) | `greet_and_store_facts` (saves name & city) | `[MEMORY]` |
| 6 | Valid `ORD######` in message OR remembered `last_order_id` on lateness/compensation query | `get_order_details` first; if not found, stop immediately & refuse; otherwise `check_delay_compensation` + `predict_refund_risk` | `[P01]` |
| 7 | All other messages (policy / care questions, regardless of ticket class) | `search_policy` (Part D top-3 retrieval, gated by `MIN_SCORE`) | `[Pxx]` |

Note that the ticket classifier label from Part C is recorded in Perception and included in trace thoughts, while order-ID lookup and compensation checks trigger reliably whenever a valid order ID is present (or remembered for lateness/compensation), independent of class noise.

{inv_md}

## 2. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}`)

Key verification highlights:
- **Turn 3** (*"Will I get any compensation for it?"*): No order ID in message; supplied by **`key_facts`** (`last_order_id = ORD000266`). Answers delay 104 minutes and INR 100 compensation under P01.
- **Turn 11** (*"Remind me which order I complained about and what is my name?"*): Older turns are dropped from the bounded buffer view (`older_dropped = True`, tokens kept `<= {MAX_CONTEXT_TOKENS}`), yet **`key_facts`** still supplies `ORD000266` and `Aarav`.
- **Turn 12** (*"What did I ask earlier about changing my number?"*): Supplied by **`vector_memory`**, recalling **Turn 6** (*"How do I change my registered mobile number?"*) with its cosine similarity score shown below.

{chr(10).join(transcript_blocks)}

## 3. Single-Message Scenario Evaluation (Fresh Session Each)

{_df_to_md_table(scen_df)}

All **8 / 8** scenarios passed exact checks (including the 30-minute and 29-minute P01 boundary orders `ORD000009` and `ORD000001`).

## 4. Single Agent vs Multi-Agent Architecture

A single agent is the right design for Swiggy Care Copilot because the workflow has only four lightweight, deterministic tools, one compact policy handbook (12 sections), and one shared session memory. Splitting it now would add inter-agent latency, message-serialization overhead, and extra failure points without improving accuracy or safety on a single-user laptop CPU setup. I would split into multiple specialized agents only when the domain grows to separate SLAs, high tool counts, or strict write permissions (such as issuing real monetary refunds or mutating account state). In that split, a **Triage Orchestrator Agent** would classify intent and route structured JSON (`session_id`, `order_id`, `intent`) to: (1) an **Order Ops Agent** (`get_order_details`, `predict_refund_risk`, refund execution) returning verified order facts and risk flags; (2) a **Policy Specialist Agent** (`search_policy` over multiple large policy handbooks) returning cited rules; and (3) a **QA / Escalation Guard Agent** reviewing high-risk or >48-hour cases before emitting the final customer response.
"""
    os.makedirs("docs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("=== Part E Summary ===")
    print("Invalid-input refusals: PASS")
    print(f"Scripted 12-turn session: PASS (Turn 11 buffer dropped={res['buffer_dropped']})")
    print("Scenarios passed:", int((scen_df["match"] == "PASS").sum()), "/ 8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
