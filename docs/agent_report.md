# Care Agent Report — Tools, Memory, and Evaluation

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

### Invalid-Input Refusal Examples

1. **Empty / whitespace-only message** (`"   "`):
   - Tools called: `[]` (expected `[]`)
   - Answer: `Please enter a non-empty message describing your order or policy question so I can help.`
   - Trace: `[{"thought": "Input message is empty or whitespace-only. Refuse politely without calling any tool.", "action": "refuse", "action_input": {"reason": "empty_message"}, "observation": {"status": "refused", "message": "Please enter a non-empty message describing your order or policy question so I can help."}}]`

2. **Malformed order ID** (`"Where is ORD00026?"`):
   - Tools called: `[]` (expected `[]`)
   - Answer: `I could not look up 'ORD00026' because it is not a valid order ID. Order IDs must start with 'ORD' followed by exactly 6 digits (for example, ORD000266).`
   - Trace: `[{"thought": "Perceived malformed order ID 'ORD00026'. Refuse politely without calling any tool.", "action": "refuse", "action_input": {"order_id": "ORD00026", "reason": "malformed_order_id"}, "observation": {"status": "refused", "perception": {"raw_text": "Where is ORD00026?", "order_id": "ORD00026", "order_id_valid": false, "category": "food_quality", "confidence": 0.3849, "turn": 1}}}]`

3. **Well-formed but unknown order ID** (`"ORD999999 never reached me"`):
   - Tools called: `['get_order_details']` (expected `["get_order_details"]` exactly once)
   - Answer: `I'm sorry, I could not find order ORD999999 in our records. Please double-check the 6-digit order number and try again.`
   - Trace: `[{"thought": "Detected valid order ID ORD999999 (class=late_delivery, conf=0.91). Call get_order_details first to verify existence.", "action": "get_order_details", "action_input": {"order_id": "ORD999999"}, "observation": {"error": "Order 'ORD999999' was not found."}}]`


## 2. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

Key verification highlights:
- **Turn 3** (*"Will I get any compensation for it?"*): No order ID in message; supplied by **`key_facts`** (`last_order_id = ORD000266`). Answers delay 104 minutes and INR 100 compensation under P01.
- **Turn 11** (*"Remind me which order I complained about and what is my name?"*): Older turns are dropped from the bounded buffer view (`older_dropped = True`, tokens kept `<= 150`), yet **`key_facts`** still supplies `ORD000266` and `Aarav`.
- **Turn 12** (*"What did I ask earlier about changing my number?"*): Supplied by **`vector_memory`**, recalling **Turn 6** (*"How do I change my registered mobile number?"*) with its cosine similarity score shown below.

### Turn 1
- **User**: Hi, I am Aarav from Pune.
- **Answer**: Hi Aarav from Pune! How can I help with your Swiggy order or a policy question today? [MEMORY]
- **Predicted category**: `late_delivery` (conf `0.5001`)
- **Tools called**: `none`
- **Memory component used**: `key_facts`
- **Buffer view size (approx tokens)**: `24` / `150`
- **Older turns dropped from buffer view?**: `False`
- **Recalled turns (vector memory)**: none

### Turn 2
- **User**: My order ORD000266 was very late.
- **Answer**: Order ORD000266 (Bengaluru, Gold, UPI): promised 30 min, actual 134 min, delay 104 minutes. Delay compensation under P01: INR 100. Predicted refund risk: 0.8632 (high risk). [P01]
- **Predicted category**: `late_delivery` (conf `0.9848`)
- **Tools called**: `get_order_details, check_delay_compensation, predict_refund_risk`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `57` / `150`
- **Older turns dropped from buffer view?**: `False`
- **Recalled turns (vector memory)**: none

### Turn 3
- **User**: Will I get any compensation for it?
- **Answer**: Order ORD000266 (Bengaluru, Gold, UPI): promised 30 min, actual 134 min, delay 104 minutes. Delay compensation under P01: INR 100. Predicted refund risk: 0.8632 (high risk). [P01]
- **Predicted category**: `refund_status` (conf `0.8001`)
- **Tools called**: `get_order_details, check_delay_compensation, predict_refund_risk`
- **Memory component used**: `key_facts`
- **Buffer view size (approx tokens)**: `91` / `150`
- **Older turns dropped from buffer view?**: `False`
- **Recalled turns (vector memory)**: none

### Turn 4
- **User**: Also what is the refund timeline for UPI?
- **Answer**: P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- **Predicted category**: `refund_status` (conf `0.9483`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `148` / `150`
- **Older turns dropped from buffer view?**: `False`
- **Recalled turns (vector memory)**: Turn 2 (sim=0.2707): "My order ORD000266 was very late."; Turn 3 (sim=0.2178): "Will I get any compensation for it?"

### Turn 5
- **User**: Can I use two promo codes next time?
- **Answer**: P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- **Predicted category**: `app_or_account` (conf `0.6531`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `132` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 2 (sim=0.2399): "My order ORD000266 was very late."; Turn 3 (sim=0.1533): "Will I get any compensation for it?"

### Turn 6
- **User**: How do I change my registered mobile number?
- **Answer**: P09 - Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Predicted category**: `app_or_account` (conf `0.9879`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `147` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 5 (sim=0.2203): "Can I use two promo codes next time?"; Turn 2 (sim=0.1347): "My order ORD000266 was very late."

### Turn 7
- **User**: Do Gold members get free delivery?
- **Answer**: P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- **Predicted category**: `wrong_or_missing_item` (conf `0.5310`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `133` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 2 (sim=0.1921): "My order ORD000266 was very late."; Turn 3 (sim=0.1879): "Will I get any compensation for it?"

### Turn 8
- **User**: The app freezes on the cart page.
- **Answer**: P10 - App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- **Predicted category**: `app_or_account` (conf `0.9868`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `137` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 2 (sim=0.1882): "My order ORD000266 was very late."; Turn 7 (sim=0.1296): "Do Gold members get free delivery?"

### Turn 9
- **User**: What is the cancellation fee after the restaurant accepts?
- **Answer**: P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- **Predicted category**: `refund_status` (conf `0.6309`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `144` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 4 (sim=0.3241): "Also what is the refund timeline for UPI?"; Turn 7 (sim=0.3065): "Do Gold members get free delivery?"

### Turn 10
- **User**: Is Cash on Delivery allowed for a 2500 rupee order?
- **Answer**: P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- **Predicted category**: `payment_failure` (conf `0.9352`)
- **Tools called**: `search_policy`
- **Memory component used**: `none`
- **Buffer view size (approx tokens)**: `148` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 7 (sim=0.4200): "Do Gold members get free delivery?"; Turn 9 (sim=0.2303): "What is the cancellation fee after the restaurant accepts?"

### Turn 11
- **User**: Remind me which order I complained about and what is my name?
- **Answer**: Your name is Aarav, you are from Pune, and the order you complained about is ORD000266. [MEMORY]
- **Predicted category**: `wrong_or_missing_item` (conf `0.8801`)
- **Tools called**: `none`
- **Memory component used**: `key_facts`
- **Buffer view size (approx tokens)**: `132` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: none

### Turn 12
- **User**: What did I ask earlier about changing my number?
- **Answer**: Earlier in turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?" [MEMORY]
- **Predicted category**: `app_or_account` (conf `0.6706`)
- **Tools called**: `none`
- **Memory component used**: `vector_memory`
- **Buffer view size (approx tokens)**: `149` / `150`
- **Older turns dropped from buffer view?**: `True`
- **Recalled turns (vector memory)**: Turn 6 (sim=0.5552): "How do I change my registered mobile number?"; Turn 11 (sim=0.3059): "Remind me which order I complained about and what is my name?"


## 3. Single-Message Scenario Evaluation (Fresh Session Each)

| # | message | tools_called | delay_min | compensation | expected | match |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 | INR 100 | delay 104, INR 100, policy P01 | PASS |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58 | INR 50 | delay 58, INR 50, policy P01 | PASS |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | INR 50 | delay 30, INR 50, policy P01 | PASS |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | INR 0 | delay 29, INR 0 | PASS |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | INR 0 | delay 8, INR 0 | PASS |
| 6 | ORD999999 never reached me | get_order_details | - | - | order not found: only get_order_details called, polite refusal | PASS |
| 7 | Where is ORD00026? | none | - | - | malformed ID rejected, no tool called | PASS |
| 8 | How long does a card refund take? | search_policy | - | - | no order ID, search_policy used, policy P02 cited | PASS |

All **8 / 8** scenarios passed exact checks (including the 30-minute and 29-minute P01 boundary orders `ORD000009` and `ORD000001`).

## 4. Single Agent vs Multi-Agent Architecture

A single agent is the right design for Swiggy Care Copilot because the workflow has only four lightweight, deterministic tools, one compact policy handbook (12 sections), and one shared session memory. Splitting it now would add inter-agent latency, message-serialization overhead, and extra failure points without improving accuracy or safety on a single-user laptop CPU setup. I would split into multiple specialized agents only when the domain grows to separate SLAs, high tool counts, or strict write permissions (such as issuing real monetary refunds or mutating account state). In that split, a **Triage Orchestrator Agent** would classify intent and route structured JSON (`session_id`, `order_id`, `intent`) to: (1) an **Order Ops Agent** (`get_order_details`, `predict_refund_risk`, refund execution) returning verified order facts and risk flags; (2) a **Policy Specialist Agent** (`search_policy` over multiple large policy handbooks) returning cited rules; and (3) a **QA / Escalation Guard Agent** reviewing high-risk or >48-hour cases before emitting the final customer response.
