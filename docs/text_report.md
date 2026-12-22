# Text Classification Report — Ticket Triage

## 1. Text Cleaning and Preprocessing (`src/text.py`)

`clean_text(s)` runs in strict order: (1) lowercase; (2) remove URLs, order references (`order #ORD000123`), `@mentions`, and `#hashtags`; (3) remove punctuation and digits; (4) tokenize into alphabetic words and join with single spaces. Verified with assertions across all `900` tickets.

`preprocess(s)` additionally removes scikit-learn's built-in English stop words and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

### Five Sample Tickets (Original vs Cleaned)

| ticket_id | original_text | cleaned_text |
| --- | --- | --- |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| T0471 | cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162 | cancelled my order last week and the money has not returned please help |
| T0542 | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help |
| T0814 | kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue |
| T0137 | MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975 | my order is very late it was supposed to arrive minutes ago very disappointed |

### Stemming vs Lemmatization (Three Corpus Examples)

**Technique chosen**: **Stemming (`PorterStemmer`)**. It runs fast with zero external dictionary downloads and aggressively collapses morphological variants (e.g., `deliver`/`delivered`/`delivery`/`delivering`) into shared tokens, which helps linear bag-of-words / TF-IDF routing generalize across a small 720-ticket training set.

| Corpus Word | Porter Stemmer Output | Lemmatizer Output (WordNet-style) |
| --- | --- | --- |
| `delayed` | `delay` | delay (verb) / delayed (adj) |
| `delivery` | `deliveri` | delivery (noun stays 'delivery') |
| `verification` | `verif` | verification (noun stays 'verification') |

## 2. Bag of Words and TF-IDF Matrices

Computed over all `900` preprocessed tickets:

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | 170 | (900, 170) | 96.13% |
| TF-IDF (`TfidfVectorizer`) | 170 | (900, 170) | 96.13% |

### Manual TF-IDF Verification (`tfidf_manual`)

- **Ticket index**: `0` (`T0545`, category: `refund_status`)
- **Preprocessed text**: `promis refund come account disappoint`
- **Total terms in document**: `5`
- **Term chosen**: `"refund"` (count in document = `1`)
- **Total documents (`N`)**: `900`
- **Documents containing `"refund"` (`df`)**: `129`

Step-by-step arithmetic (using natural logarithm `log`):

1. `tf = 1 / 5 = 0.200000`
2. `idf = ln(900 / 129) = ln(6.976744) = 1.942582`
3. `tf_idf = 0.200000 * 1.942582 = 0.388516`
4. `tfidf_manual(corpus, 0, "refund") = 0.388516` (exact match)

Top five highest-scoring terms in `T0545` under `tfidf_manual`:

| Rank | Term | Manual TF-IDF |
| --- | --- | --- |
| 1 | `come` | 0.716704 |
| 2 | `promis` | 0.562682 |
| 3 | `account` | 0.522548 |
| 4 | `disappoint` | 0.507943 |
| 5 | `refund` | 0.388516 |

## 3. Class Balance

| Category | Count |
| --- | --- |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |

Total tickets: `900` (`150` per class, perfectly balanced; stratified 80/20 split yields `120` train and `30` test tickets per class).

## 4. Classifier 1: TF-IDF + Logistic Regression

Fitted as a scikit-learn `Pipeline` on training preprocessed texts only (`random_state=42`). Saved to `models/ticket_tfidf_v1.pkl`.

- **Train macro-F1**: `0.9680`
- **Test macro-F1**: **`0.9500`**

### Per-Class Test Metrics

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

### 6 x 6 Test Confusion Matrix (Rows = True, Columns = Predicted)

| true / pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (`clean_text`, **not** stemmed) tickets encoded into a **`(900, 384)`** embedding matrix (asserted `384` columns). Saved weights to `models/ticket_mlp_v1.pt`.

- **Architecture**: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`
- **Loss**: `nn.CrossEntropyLoss()` on raw logits and integer class indices
- **Optimizer**: `Adam(lr=0.001, weight_decay=0.0001)`
- **Regularization**: **Dropout (0.3 / 0.2)** and **L2 weight decay (`1e-4`)** to prevent the MLP from memorizing the 720 training embeddings while retaining generalization to paraphrased complaints.
- **Epochs**: `120` (5-step loop: `zero_grad`, forward, loss, `backward`, `step`).
- **Evaluation**: `model.eval()` with `torch.no_grad()`.
- **Train macro-F1**: `0.9889`
- **Test macro-F1**: **`0.9722`**

### Training Loss (Every 10 Epochs)

| epoch | train_loss |
| --- | --- |
| 10.0000 | 1.7321 |
| 20.0000 | 1.5819 |
| 30.0000 | 1.2944 |
| 40.0000 | 0.8990 |
| 50.0000 | 0.5608 |
| 60.0000 | 0.3504 |
| 70.0000 | 0.2316 |
| 80.0000 | 0.1605 |
| 90.0000 | 0.1385 |
| 100.0000 | 0.1201 |
| 110.0000 | 0.0952 |
| 120.0000 | 0.0832 |

**Loss & overfitting assessment**: Training loss drops steadily from `1.7321` at epoch 10 to `0.0832` at epoch 120, reaching a train macro-F1 of `0.9889`. Comparing this against the test macro-F1 of `0.9722` shows a gap of `0.0167`, indicating minimal overfitting with strong generalization to unseen test tickets.

### Per-Class Test Metrics

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9667 | 0.9667 | 0.9667 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 1.0000 | 1.0000 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |

### 6 x 6 Test Confusion Matrix (Rows = True, Columns = Predicted)

| true / pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 0 | 0 | 30 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 1 | 29 |

## 6. Model Comparison, Error Analysis, and Routing Choice

### Side-by-Side F1 Comparison (Test Set)

| metric | TF-IDF + Logistic Regression | MiniLM + PyTorch MLP |
| --- | --- | --- |
| macro_f1 | 0.9500 | 0.9722 |
| f1_app_or_account | 0.9180 | 0.9667 |
| f1_food_quality | 0.9655 | 0.9831 |
| f1_late_delivery | 0.9508 | 1.0000 |
| f1_payment_failure | 0.9677 | 0.9836 |
| f1_refund_status | 0.9474 | 0.9333 |
| f1_wrong_or_missing_item | 0.9508 | 0.9667 |

### Error Analysis (Distinct Test Misclassifications)

| classifier | ticket_id | ticket_text | true_category | predicted_category | likely_cause |
| --- | --- | --- | --- | --- | --- |
| MiniLM + PyTorch MLP | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Cross-category distractor clause (', also ...') introduces strong keywords from another queue. |
| MiniLM + PyTorch MLP | T0273 | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | wrong_or_missing_item | refund_status | Cross-category distractor clause (', also ...') introduces strong keywords from another queue. |
| MiniLM + PyTorch MLP | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Cross-category distractor clause (', also ...') introduces strong keywords from another queue. |
| MiniLM + PyTorch MLP | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Cross-category distractor clause (', also ...') introduces strong keywords from another queue. |
| MiniLM + PyTorch MLP | T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Cross-category distractor clause (', also ...') introduces strong keywords from another queue. |

### Chosen Routing Classifier for Parts E and F

**Chosen classifier**: **`MiniLM + PyTorch MLP`** (`chosen_classifier = "mlp"`). *Limitation acknowledged*: per Part C task 6, the routing classifier is selected by comparing test-set macro-F1 (`0.9500` for TF-IDF + LR vs `0.9722` for MiniLM + MLP). `MiniLM + PyTorch MLP` is wired into `src/text.py:classify_ticket(text)` so both the Part E agent and the Part F `/triage` endpoint reuse it directly.
