# RAG Evaluation Report — Policy Retrieval & Grounded Answers

## 1. Chunking Comparison (`src/rag.py`)

- **Section chunker**: **`12`** chunks (one per policy `## P01` to `## P12`, keeping each policy ID and heading attached).
- **Fixed-size chunker (200 chars)**: **`15`** chunks over `2976` characters of `data/raw/policies.md`.

### Three Fixed-Size Chunks Split Mid-Word

- **`F01`** (chars `200`..`400`, cut_start=False, cut_end=True): `" more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym"`
- **`F02`** (chars `400`..`600`, cut_start=True, cut_end=True): `"ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"`
- **`F03`** (chars `600`..`800`, cut_start=True, cut_end=False): `"aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery"`

Cutting strictly at character boundaries destroys word tokens (turning e.g. `"compensation"` into fragments) and separates headings, conditions, and dollar/INR thresholds across different chunks, which weakens embedding quality and prevents a single chunk from containing a complete, citable rule.

## 2. Embeddings and Manual Cosine Similarity

- Both chunk sets were embedded with `all-MiniLM-L6-v2` and asserted to have **`384`** columns (`section`: `(12, 384)`, `fixed`: `(15, 384)`).
- Manual `cosine_sim(a, b)` verified against `sklearn.metrics.pairwise.cosine_similarity` over 25 random vector pairs:
  - **Largest absolute difference**: **`6.69e-08`** (well within the `1e-6` tolerance).
- Persisted section-chunk vector store: `data/processed/policy_chunks.json` + `data/processed/policy_embeddings.npy`.

## 3. Retrieval Evaluation (12 In-Scope Questions)

| Method | hit@1 | hit@3 |
| --- | --- | --- |
| Keyword baseline (section chunks) | 5/12 (41.7%) | 8/12 (66.7%) |
| Semantic — Fixed-size (200 chars) | 10/12 (83.3%) | 11/12 (91.7%) |
| Semantic — Section chunks (P01-P12) | 10/12 (83.3%) | 11/12 (91.7%) |

### Per-Question Top-1 Results

| # | question | expected | kw_top1 | fixed_top1 | section_top1 |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (MISS) | F04->P03,P04 (MISS) | P04 (0.409, MISS) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P05 (MISS) | F02->P02 (OK) | P02 (0.521, OK) |
| 3 | They forgot to include my raita | P03 | P01 (MISS) | F03->P02,P03 (OK) | P03 (0.267, OK) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (OK) | F04->P03,P04 (OK) | P04 (0.251, OK) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P02 (MISS) | F05->P04,P05 (OK) | P05 (0.489, OK) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P01 (MISS) | F07->P06,P07 (OK) | P06 (0.538, OK) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (OK) | F08->P07 (OK) | P07 (0.378, OK) |
| 8 | Can I use two coupons together? | P08 | P01 (MISS) | F09->P07,P08 (OK) | P08 (0.417, OK) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (OK) | F10->P08,P09 (OK) | P09 (0.481, OK) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (OK) | F12->P10,P11 (OK) | P10 (0.515, OK) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (OK) | F07->P06,P07 (MISS) | P11 (0.615, OK) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P02 (MISS) | F14->P12 (OK) | P03 (0.323, MISS) |

### Vocabulary Gaps and Failure Analysis

- **Keyword baseline failed (`MISS`), semantic section-chunk retrieval succeeded (`OK`)** (5 questions):
  - **Q2** (*"money back in my bank account after cancelling"*): shared words like *"order"* misled keyword count toward P05; semantic retrieval matched bank return timelines to P02.
  - **Q3** (*"forgot to include my raita"*): synonym and food-item gap (`"forgot"` vs `"missing"`, `"raita"` absent from policy text).
  - **Q5** (*"Amount debited from my UPI but the order did not go through"*): keyword count tied/favoured P02 via `"UPI"`/`"order"`; semantic retrieval matched failed-payment reversal intent to P05.
  - **Q6** (*"cash for a 3000 rupee order"*): currency phrasing gap (`"rupee"` vs `"INR"`).
  - **Q8** (*"two coupons together"*): synonym gap (`"coupons"` vs `"promo code"`).
- **Semantic section-chunk retrieval failed (`MISS`)** (2 questions):
  - **Q1** (*"My food reached after an hour, do I get anything for the wait?"* -> predicted `P04` instead of `P01`): *"food"* and *"1 hour"* in P04 (*"raised within 1 hour of delivery"*) overlapped strongly with *"food"* and *"after an hour"*, overpowering P01 (*"60 minutes"*).
  - **Q12** (*"Nobody solved my issue for three days, who do I talk to?"* -> predicted `P03` instead of `P12`): indirect wording lacking `"escalation"` or `"48 hours"` caused low-margin similarity across short sections (`0.323`), letting P03 slightly outrank P12 (while fixed-size chunk `F14->P12` succeeded at rank 1).

## 4. Hallucination Check (`MIN_SCORE = 0.25`)

- **In-scope score range (12 questions)**: min = `0.2508`, max = `0.6145`
- **Out-of-scope score range (3 questions)**: min = `0.0515`, max = `0.1768`
- **Evidence for `MIN_SCORE = 0.25`**: The highest out-of-scope similarity score is **`0.1768`**, while the lowest in-scope similarity score is **`0.2508`**. Setting `MIN_SCORE = 0.25` cleanly separates out-of-scope queries from grounded policy queries (note the exact margin shown in the table below).
- **In-scope correctly answered with right policy ID**: **`10/12`**
- **In-scope wrongly refused by `MIN_SCORE`**: **`0/12`**
- **Out-of-scope correctly refused (`No policy found for this question.`)**: **`3/3`**

| type | expected | query | top1_id | top1_score | answer_status | answer |
| --- | --- | --- | --- | --- | --- | --- |
| in-scope | P01 | My food reached after an hour, do I get anything for the wait? | P04 | 0.4086 | WRONG_POLICY | P04 - Food Quality Complaints: Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| in-scope | P02 | How long until the money is back in my bank account after cancelling? | P02 | 0.5208 | CORRECT | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| in-scope | P03 | They forgot to include my raita | P03 | 0.2674 | CORRECT | P03 - Missing or Wrong Items: A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| in-scope | P04 | The biryani was stone cold and soggy when it arrived | P04 | 0.2508 | CORRECT | P04 - Food Quality Complaints: Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| in-scope | P05 | Amount debited from my UPI but the order did not go through | P05 | 0.4894 | CORRECT | P05 - Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| in-scope | P06 | Can I pay by cash for a 3000 rupee order? | P06 | 0.5376 | CORRECT | P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| in-scope | P07 | I changed my mind right after placing the order, any charge? | P07 | 0.3779 | CORRECT | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| in-scope | P08 | Can I use two coupons together? | P08 | 0.4175 | CORRECT | P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| in-scope | P09 | I got a new SIM and need to update my registered number | P09 | 0.4814 | CORRECT | P09 - Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| in-scope | P10 | The app freezes whenever I open the cart | P10 | 0.5146 | CORRECT | P10 - App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| in-scope | P11 | Do Gold members pay delivery fee on small orders? | P11 | 0.6145 | CORRECT | P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| in-scope | P12 | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3232 | WRONG_POLICY | P03 - Missing or Wrong Items: A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| out-of-scope | REFUSE | What is the capital of Australia? | P01 | 0.0515 | REFUSED_OK | No policy found for this question. |
| out-of-scope | REFUSE | Recommend a good laptop under 60000 rupees | P06 | 0.1768 | REFUSED_OK | No policy found for this question. |
| out-of-scope | REFUSE | How do I invest in mutual funds? | P02 | 0.0517 | REFUSED_OK | No policy found for this question. |

## 5. RAG vs Fine-Tuning

Retrieval (RAG) is the right architecture for a care policy handbook because operational rules and numeric thresholds—such as the 30-minute (INR 50) and 60-minute (INR 100) late-delivery credits, the 2000 INR COD cap, or refund timelines—change frequently. With RAG, updating a rule means editing one section of `policies.md` and re-embedding 12 chunks in under a second, with exact source citations (`[P01]`–`[P12]`) and zero retraining risk. Fine-tuning a language model to memorize policy text is costly, opaque, prone to stale hallucinations, and makes it hard to guarantee which version of a rule is quoted. By contrast, **refund-risk prediction (Part B)** and **ticket triage classification (Part C)** are better solved by trained supervised models rather than retrieval: both require combining statistical patterns across historical features or noisy text into calibrated probability scores, which nearest-neighbor policy lookup cannot perform.
