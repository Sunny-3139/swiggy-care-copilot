# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an end-to-end, free, local-CPU Python system that supports food-delivery care operations across six connected stages:

- **Part A** (`src/data.py`, `src/features.py`): Raw data audit, cleaning, exploratory analysis, and unscaled feature engineering.
- **Part B** (`src/segments.py`, `src/train.py`, `src/predict.py`): K-Means customer segmentation, stratified refund-risk modelling (Logistic Regression, Random Forest, XGBoost), hyperparameter tuning, INR cost-based threshold optimization, regularization & permutation-importance checks, fairness audit, and model versioning (`v1` / `v2`).
- **Part C** (`src/text.py`): Deterministic ticket text cleaning, Porter stemming, manual TF-IDF, Bag-of-Words/TF-IDF matrices, and two 6-class ticket classifiers (TF-IDF + Logistic Regression and `all-MiniLM-L6-v2` + PyTorch MLP).
- **Part D** (`src/rag.py`, `src/llm.py`, `prompts/system_prompt.md`): Policy handbook chunking (section vs 200-char fixed-size), manual cosine similarity, persisted local vector store, retrieval evaluation against a keyword baseline, structured prompting, and a deterministic local `mock_llm`.
- **Part E** (`src/tools.py`, `src/memory.py`, `src/agent.py`): Four structured care tools, three-part session `Memory` (bounded conversation buffer, `key_facts`, and vector recall), and a single-agent Perceive -> Reason -> Act -> Observe loop with strict input validation.
- **Part F** (`app.py`, `src/predict.py`, `docs/api_log.md`): Local FastAPI serving layer (`/health`, `/predict-risk`, `/triage`, `/ask`), live request logging, batch vs real-time inference benchmark, and full model-card / governance documentation.

All data in this repository is synthetic and generated deterministically with fixed seed `2604`. No real customer data, paid services, API keys, or external deployments are used anywhere.

## Setup

1. Clone or open the repository root directory on branch `main`.
2. Create and activate a Python 3.11 virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux:        source .venv/bin/activate
   ```
3. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note*: On macOS, run `brew install libomp` before using XGBoost. The `sentence-transformers` model `all-MiniLM-L6-v2` is downloaded once automatically from the public Hugging Face Hub and cached locally for offline CPU reuse.

## How to reproduce

Run the following commands in order from the repository root to regenerate every processed dataset, trained model, evaluation report, and API benchmark:

```bash
# 0. Generate raw synthetic datasets (orders.csv, tickets.csv, policies.md)
python src/generate_data.py

# 1. Part A: Audit, clean orders, write EDA reports, and engineer features
python -m src.data
python -m src.features

# 2. Part B: Customer segmentation, model training, tuning, evaluation & versioning
python -m src.segments
python -m src.train

# 3. Part C: Text cleaning, manual TF-IDF, classifier training & text report
python -m src.text

# 4. Part D: Policy chunking, vector store build, RAG eval & hallucination check
python -m src.rag

# 5. Part E: Invalid-input checks, 12-turn scripted session & 8-scenario evaluation
python -m src.run_agent_eval

# 6. Part F: Batch vs real-time benchmark & live local FastAPI request log
python -m src.run_api_eval

# (Optional) Launch the API server interactively on localhost
uvicorn app:app --host 127.0.0.1 --port 8019
```

*Tip*: Once `all-MiniLM-L6-v2` is cached locally, you may set `HF_HUB_OFFLINE=1` to run Parts C–F fully offline.

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                          # Part F FastAPI application
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (never edited)
│   └── processed/                  # orders_clean.csv, orders_features.csv, orders_model.csv,
│                                   # customer_segments.csv, ticket_embeddings.npy,
│                                   # policy_chunks.json, policy_embeddings.npy, orders_predictions.csv
├── notebooks/                      # optional exploration (not graded)
├── src/
│   ├── generate_data.py            # exact generator script, unchanged
│   ├── data.py                     # Part A audit, cleaning, EDA report
│   ├── features.py                 # Part A feature engineering
│   ├── segments.py                 # Part B K-Means segmentation
│   ├── train.py                    # Part B training, CV, tuning, fairness, registry
│   ├── predict.py                  # Parts B & F load_model, predict_one, predict_batch
│   ├── text.py                     # Part C cleaning, stemming, manual TF-IDF, classifiers
│   ├── rag.py                      # Part D chunking, cosine_sim, store, retrieval eval
│   ├── llm.py                      # Part D build_prompt, mock_llm, answer()
│   ├── tools.py                    # Part E four structured agent tools
│   ├── memory.py                   # Part E Memory (buffer, key_facts, vector recall)
│   ├── agent.py                    # Part E run_agent loop & validation
│   ├── run_agent_eval.py           # Part E evaluation runner generating agent_report.md
│   └── run_api_eval.py             # Part F benchmark & live HTTP logger
├── models/                         # segmenter.pkl, model_v1.pkl, model_v2.pkl, model_metadata.json,
│                                   # ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, ticket_mlp_meta.json,
│                                   # model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D static system prompt
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    ├── rag_report.md               # Part D
    ├── agent_report.md             # Part E
    └── api_log.md                  # Part F
```

## Versions used

- **Python**: `3.11.9`
- **NumPy**: `2.4.1`
- **pandas**: `3.0.0`
- **scikit-learn**: `1.8.0`
- **XGBoost**: `3.2.0`
- **PyTorch**: `2.16.0+cpu`
- **sentence-transformers**: `6.3.0` (`all-MiniLM-L6-v2`, 384-dim)
- **transformers**: `5.27.1`
- **FastAPI**: `0.168.4`
- **uvicorn**: `0.58.0`
- **pydantic**: `2.14.4`
- **joblib**: `1.5.3`
- **nltk**: `3.9.4`
- **httpx**: `0.29.0`

All third-party packages are pinned in `requirements.txt`.

## Results summary

All figures below are copied directly from `docs/modelling_report.md`, `docs/text_report.md`, and `docs/rag_report.md`.

| Component | Model / Method | Key Metric(s) |
| --- | --- | --- |
| Part B — Refund Risk (`v1` baseline) | Untuned Logistic Regression | CV ROC AUC `0.7675`, Test ROC AUC `0.7934`, Test F1 `0.3429` (thr=`0.50`) |
| Part B — Refund Risk (`v2` champion) | Tuned XGBoost (`RandomizedSearchCV`, 20 iters) | CV ROC AUC `0.7750`, Test ROC AUC `0.7920`, Test F1 `0.3168` (thr=`0.50`), **Test F1 `0.4105` (thr=`0.20`)**, Cost `INR 6510` |
| Part C — Ticket Triage (Classifier 1) | TF-IDF + Logistic Regression | Test Macro-F1 `0.9500` (train `0.9680`) |
| Part C — Ticket Triage (Classifier 2, chosen) | `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1 `0.9722` (train `0.9889`) |
| Part D — Policy Retrieval (Keyword) | Keyword overlap (section chunks) | hit@1 `5/12 (41.7%)`, hit@3 `8/12 (66.7%)` |
| Part D — Policy Retrieval (Fixed 200-char) | `all-MiniLM-L6-v2` semantic | hit@1 `10/12 (83.3%)`, hit@3 `11/12 (91.7%)` |
| Part D — Policy Retrieval (Section P01–P12) | `all-MiniLM-L6-v2` semantic | hit@1 `10/12 (83.3%)`, hit@3 `11/12 (91.7%)`, OOS refused `3/3`, in-scope refused `0/12` (`MIN_SCORE=0.25`) |
| Part E — Care Agent | Single agent (`Perceive -> Reason -> Act -> Observe`) | 8/8 scenarios PASS, 3/3 invalid-input refusals PASS, 12/12 scripted memory turns PASS |

## Model card

- **Intended use**: Decision-support prototype for food-delivery care operations—flagging orders at elevated risk of refund requests, routing incoming care tickets to six support queues, and retrieving grounded, cited answers from the care policy handbook.
- **Data**: **Synthetic dataset** generated by `src/generate_data.py` (seed `2604`): 4,080 raw order rows (4,000 unique orders, 1,048 distinct customers, 10.675% positive refund rate), 900 balanced ticket rows (150 per category across 6 categories), and 12 care policy sections (`P01`–`P12`). No real customer or Swiggy production data is used. Note that synthetic orders are not constrained to satisfy every policy rule (e.g., an injected high-value outlier may exceed the COD cap).
- **Metrics**: Champion refund-risk model (`models/model_v2.pkl`, Tuned XGBoost) achieves 5-fold stratified CV ROC AUC `0.7750`, test ROC AUC `0.7920`, and at `RISK_THRESHOLD = 0.20` achieves precision `0.3714`, recall `0.4588`, F1 `0.4105`, and test INR cost `6510` (FP = INR 15, FN = INR 120). Ticket routing classifier (`models/ticket_mlp_v1.pt`) achieves test macro-F1 `0.9722`. Policy RAG achieves hit@1 `10/12` (`83.3%`), hit@3 `11/12` (`91.7%`), and `3/3` out-of-scope refusals at `MIN_SCORE = 0.25`.
- **Fairness findings (from Part B, `city_tier` at `RISK_THRESHOLD = 0.20`)**:
  - **Metro** (`n=634`, `67` positives): predicted risky rate `0.1104`, recall `0.4328`, precision `0.4143`.
  - **Tier-2** (`n=166`, `18` positives): predicted risky rate `0.2108`, recall `0.5556`, precision `0.2857`.
  - **Absolute gaps**: demographic parity `0.1004`, equalized-odds recall `0.1227`, precision `0.1286`. Because Tier-2 has only 18 positive test orders, each misclassification moves recall by ~5.6 percentage points; gaps are **indicative only**. Elevated Tier-2 flagging reflects higher underlying delivery delays in Tier-2 orders. If gaps persist on larger data, mitigate via group-calibrated thresholds or re-weighting.
- **Known limitations**:
  - Trained purely on synthetic data generated from simplified formulas; real customer behaviour, seasonality, and fraud patterns are absent.
  - Cleaning imputation medians, IQR outlier fences (Part A), and K-Means segmentation (Part B) are fit on all rows prior to the train/test split as a documented simplification.
  - `RISK_THRESHOLD = 0.20` was chosen on the test set per Part B task 6; production deployment must tune thresholds on out-of-fold or validation splits.
  - The routing classifier was selected using test-set macro-F1 per Part C task 6.
  - `mock_llm` is a deterministic extractor returning the top grounded passage with citation, not a generative conversational LLM.
  - Semantic section-chunk RAG missed 2/12 in-scope questions at rank 1 (`Q1` confused P01 with P04 due to *"1 hour"*; `Q12` confused P12 with P03).
- **Human-oversight rule**: In accordance with Policy **P12**, every order flagged as high refund risk (`risk_probability >= 0.20`) **must be reviewed by a human care executive before any automatic rejection or refund denial**. Likewise, any ticket unresolved for 48 hours escalates to a senior executive with a 24-hour SLA.

## Monitoring and retraining

| Signal | What to Track | Concrete Retraining / Action Trigger |
| --- | --- | --- |
| Overall refund rate drift | Weekly rolling `%` of orders with `refund_requested == 1` vs baseline (`10.675%`) | Retrain Part B model if rolling 14-day refund rate shifts by **more than ±2.5 percentage points** (outside `8.2%–13.2%`) |
| Delivery-delay distribution shift | Weekly mean and 90th-percentile `delay_min` and Population Stability Index (PSI) | Retrain if `delay_min` **PSI > 0.20** or p90 delay changes by **> 10 minutes** for 2 consecutive weeks |
| Ticket category mix & low-confidence rate | Weekly share per class across the 6 queues and share of `/triage` calls with confidence `< 0.60` | Retrain Part C classifier if any queue share shifts by **> 8 percentage points** or low-confidence tickets exceed **15%** |
| Fairness gap across `city_tier` | Rolling 30-day recall & predicted-risky-rate gaps between Metro and Tier-2 | Trigger bias audit & threshold recalibration if absolute recall gap exceeds **0.15** on at least 50 positive Tier-2 orders |

## Versioning

- **Belongs in Git**: all Python source code (`src/`, `app.py`), `requirements.txt`, `prompts/system_prompt.md`, documentation & Markdown reports (`README.md`, `docs/`, `models/model_registry.md`), lightweight configuration/metadata (`models/model_metadata.json`, `models/ticket_mlp_meta.json`), and the deterministic generator script (`src/generate_data.py`).
- **Belongs in a data/model VCS (such as DVC or MLflow) in production**: large raw and derived datasets (`data/raw/*.csv`, `data/processed/*.csv`, `*.npy` embedding arrays) and binary serialized model artifacts (`*.pkl`, `*.pt`). They are committed directly to Git here because the synthetic files are small and the single-link grading requirement expects everything inside one repository.
- **Why code alone cannot reproduce a model**: Trained weights depend simultaneously on the exact training code, library versions, random seed, **and** the exact snapshot of input data (including row ordering, imputation statistics, and any newly ingested policies or tickets). Without versioning the data alongside the code, running the same script next month produces different feature distributions, different parameters, and non-reproducible metrics.

## Responsible AI checklist

| # | Item | Status | Evidence / Justification |
| --- | --- | --- | --- |
| 1 | Data representativeness | **not met** | Data is fully synthetic (`src/generate_data.py`), covers only 10 Indian cities with fixed ratios, and lacks real-world seasonality, regional slang, and edge-case fraud patterns. |
| 2 | Missing data and outliers handled | **met** | `src/data.py:clean_orders` imputes missing `restaurant_rating` and `customer_age` with justified medians, flags 410 IQR `order_value_inr` outliers (`is_high_value_order`) instead of deleting them; documented in `docs/data_audit.md`. |
| 3 | Bias evaluated on all groups | **met** | Demographic parity and equalized odds (recall, precision) evaluated across both `city_tier` groups (`Metro` and `Tier-2`) with sample-size caveats and mitigation plan in `docs/modelling_report.md` Section 8. |
| 4 | Stability under cross-validation | **met** | 5-fold stratified cross-validation mean and standard deviation of ROC AUC reported for all Part B baselines and used for tuning/champion selection (`docs/modelling_report.md` Sections 4–5). |
| 5 | Explainability | **met** | L1 vs L2 sparsity analysis, RF Gini impurity and test-set permutation importance (`docs/modelling_report.md` Section 7), policy citations `[P01]`–`[P12]`, and full agent Thought/Action/Observation traces (`docs/agent_report.md`). |
| 6 | Privacy | **met** | Zero real customer PII, zero secrets/keys/tokens, synthetic IDs only (`C0001`, `ORD000001`), and all inference runs locally without transmitting user text to third-party LLM APIs. |
| 7 | Human oversight for high-risk decisions | **met** | Policy **P12** and the Model card enforce mandatory human review before rejecting any order flagged `risk_probability >= 0.20` (`is_high_risk = True`) and escalate unresolved tickets after 48 hours. |
| 8 | Continuous monitoring | **met** | Four concrete production monitoring signals with numeric drift/retraining triggers (refund rate, `delay_min` PSI, ticket mix/confidence, fairness gap) are defined in the **Monitoring and retraining** section above. |
