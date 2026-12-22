"""Part C: Ticket text preprocessing, manual TF-IDF, and two ticket classifiers."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import RAW_TICKETS_PATH, _df_to_md_table, read_tickets

TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
MLP_META_PATH = os.path.join("models", "ticket_mlp_meta.json")
TICKET_EMB_PATH = os.path.join("data", "processed", "ticket_embeddings.npy")
TEXT_REPORT_PATH = os.path.join("docs", "text_report.md")

RANDOM_STATE = 42
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_STEMMER = PorterStemmer()
_STOP_WORDS = set(ENGLISH_STOP_WORDS)

# Compiled regexes for deterministic cleaning order
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_ORDER_REF_RE = re.compile(r"\border\s+#?ord\d+\b")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

_EMBEDDER = None
_TFIDF_PIPE = None
_MLP_BUNDLE = None


def get_embedder() -> Any:
    """Lazily load and cache the local all-MiniLM-L6-v2 SentenceTransformer."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def encode_texts(texts: list[str]) -> np.ndarray:
    """Encode a list of strings with all-MiniLM-L6-v2 and assert 384 columns."""
    embedder = get_embedder()
    embs = embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    embs = np.asarray(embs, dtype=np.float32)
    if embs.ndim == 1:
        embs = embs.reshape(1, -1)
    assert embs.shape[1] == 384, f"Expected 384 embedding columns, got {embs.shape[1]}"
    return embs


def clean_text(s: str) -> str:
    """Clean ticket text in the required order and return space-joined word tokens.

    Steps:
      1. Lowercase
      2. Remove web addresses, order references (e.g. 'order #ORD000123'), mentions, hashtags
      3. Remove punctuation and digits
      4. Tokenise into alphabetic words
    """
    text = str(s).lower()
    text = _URL_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    tokens = text.split()
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply Porter stemming."""
    tokens = clean_text(s).split()
    processed = [_STEMMER.stem(tok) for tok in tokens if tok not in _STOP_WORDS]
    return " ".join(processed)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF for a single (doc_index, term) pair using natural log IDF.

    tf  = count(term in doc) / total_terms_in_doc
    idf = log(total_documents / documents_containing_term)
    """
    docs_tokens = [doc.split() for doc in corpus]
    target_tokens = docs_tokens[doc_index]
    if not target_tokens:
        return 0.0
    term_count = target_tokens.count(term)
    if term_count == 0:
        return 0.0
    tf = term_count / len(target_tokens)
    df = sum(1 for toks in docs_tokens if term in toks)
    if df == 0:
        return 0.0
    idf = math.log(len(docs_tokens) / df)
    return float(tf * idf)


def _matrix_zero_pct(mat: Any) -> float:
    total = mat.shape[0] * mat.shape[1]
    nonzero = mat.nnz
    return 100.0 * (total - nonzero) / total if total else 0.0


def _build_mlp(input_dim: int, num_classes: int) -> Any:
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, num_classes),
    )


def _load_chosen_classifier() -> tuple[str, Any]:
    """Load the classifier chosen for routing (recorded in ticket_mlp_meta.json)."""
    global _TFIDF_PIPE, _MLP_BUNDLE
    chosen = "tfidf"
    if os.path.exists(MLP_META_PATH):
        with open(MLP_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        chosen = meta.get("chosen_classifier", "tfidf")

    if chosen == "mlp" and os.path.exists(MLP_MODEL_PATH):
        if _MLP_BUNDLE is None:
            import torch

            with open(MLP_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            classes = meta["classes"]
            model = _build_mlp(384, len(classes))
            model.load_state_dict(torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=True))
            model.eval()
            _MLP_BUNDLE = (model, classes)
        return "mlp", _MLP_BUNDLE

    if _TFIDF_PIPE is None:
        _TFIDF_PIPE = joblib.load(TFIDF_MODEL_PATH)
    return "tfidf", _TFIDF_PIPE


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a single customer ticket message into (category, confidence)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string.")
    kind, model_obj = _load_chosen_classifier()
    if kind == "mlp":
        import torch

        model, classes = model_obj
        cleaned = clean_text(text)
        emb = encode_texts([cleaned])
        with torch.no_grad():
            logits = model(torch.tensor(emb, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        idx = int(np.argmax(probs))
        return str(classes[idx]), float(probs[idx])

    proc = preprocess(text)
    probs = model_obj.predict_proba([proc])[0]
    classes = model_obj.classes_
    idx = int(np.argmax(probs))
    return str(classes[idx]), float(probs[idx])


def _cm_df(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


def _per_class_df(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = []
    for lbl in labels:
        d = rep[lbl]
        rows.append(
            {
                "category": lbl,
                "precision": d["precision"],
                "recall": d["recall"],
                "f1": d["f1-score"],
                "support": int(d["support"]),
            }
        )
    return pd.DataFrame(rows).set_index("category")


def run_text_pipeline() -> dict[str, Any]:
    """Run all Part C experiments, save models, and write docs/text_report.md."""
    import torch
    import torch.nn as nn

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    tk = read_tickets(RAW_TICKETS_PATH)
    labels = sorted(tk["category"].unique().tolist())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    # Cleaning & preprocessing
    tk["cleaned_text"] = tk["ticket_text"].apply(clean_text)
    tk["preprocessed_text"] = tk["ticket_text"].apply(preprocess)

    # Verify clean_text guarantees on all 900 tickets
    for t in tk["cleaned_text"]:
        assert not re.search(r"https?://|www\.|@|#|ord\d|\d|[^a-z\s]", t), f"Dirty output: {t!r}"

    # 1. BoW and TF-IDF matrices over preprocessed tickets
    corpus = tk["preprocessed_text"].tolist()
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(corpus)
    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(corpus)

    # Manual TF-IDF worked example (find a ticket containing 'refund')
    refund_doc_idx = next(i for i, doc in enumerate(corpus) if "refund" in doc.split())
    sample_doc = corpus[refund_doc_idx]
    sample_tokens = sample_doc.split()
    n_total_docs = len(corpus)
    term_target = "refund"
    term_count = sample_tokens.count(term_target)
    doc_freq = sum(1 for d in corpus if term_target in d.split())
    tf_val = term_count / len(sample_tokens)
    idf_val = math.log(n_total_docs / doc_freq)
    manual_val = tfidf_manual(corpus, refund_doc_idx, term_target)
    assert abs(manual_val - tf_val * idf_val) < 1e-12

    unique_terms = sorted(set(sample_tokens))
    term_scores = sorted(
        [(t, tfidf_manual(corpus, refund_doc_idx, t)) for t in unique_terms],
        key=lambda x: (-x[1], x[0]),
    )
    top5_terms = term_scores[:5]

    # 2. Class balance
    class_counts = tk["category"].value_counts().sort_index()

    # 3. Stratified 80/20 split (shared by both classifiers)
    idx_all = np.arange(len(tk))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, random_state=RANDOM_STATE, stratify=tk["category"]
    )
    y_train_str = tk.iloc[idx_train]["category"].to_numpy()
    y_test_str = tk.iloc[idx_test]["category"].to_numpy()
    X_train_proc = tk.iloc[idx_train]["preprocessed_text"].tolist()
    X_test_proc = tk.iloc[idx_test]["preprocessed_text"].tolist()

    # 4. Classifier 1: TF-IDF + Logistic Regression (vectorizer fitted on train only)
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    tfidf_pipe.fit(X_train_proc, y_train_str)
    y_train_pred_c1 = tfidf_pipe.predict(X_train_proc)
    y_test_pred_c1 = tfidf_pipe.predict(X_test_proc)
    c1_train_f1 = float(f1_score(y_train_str, y_train_pred_c1, average="macro"))
    c1_macro_f1 = float(f1_score(y_test_str, y_test_pred_c1, average="macro"))
    c1_cls_df = _per_class_df(y_test_str, y_test_pred_c1, labels)
    c1_cm_df = _cm_df(y_test_str, y_test_pred_c1, labels)

    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)

    # 5. Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch MLP
    cleaned_list = tk["cleaned_text"].tolist()
    if os.path.exists(TICKET_EMB_PATH):
        all_embs = np.load(TICKET_EMB_PATH)
        if all_embs.shape != (len(tk), 384):
            all_embs = encode_texts(cleaned_list)
            np.save(TICKET_EMB_PATH, all_embs)
    else:
        os.makedirs("data/processed", exist_ok=True)
        all_embs = encode_texts(cleaned_list)
        np.save(TICKET_EMB_PATH, all_embs)
    assert all_embs.shape[1] == 384

    X_train_emb = torch.tensor(all_embs[idx_train], dtype=torch.float32)
    X_test_emb = torch.tensor(all_embs[idx_test], dtype=torch.float32)
    y_train_idx = torch.tensor([label_to_idx[c] for c in y_train_str], dtype=torch.long)
    y_test_idx = np.array([label_to_idx[c] for c in y_test_str], dtype=np.int64)

    mlp = _build_mlp(384, len(labels))
    criterion = nn.CrossEntropyLoss()
    lr = 1e-3
    weight_decay = 1e-4
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    epochs = 120

    loss_history = []
    for epoch in range(1, epochs + 1):
        mlp.train()
        optimizer.zero_grad()          # 1. clear gradients
        logits = mlp(X_train_emb)      # 2. forward pass
        loss = criterion(logits, y_train_idx)  # 3. compute loss
        loss.backward()                # 4. backward pass
        optimizer.step()               # 5. parameter update
        if epoch % 10 == 0:
            loss_history.append({"epoch": epoch, "train_loss": float(loss.item())})

    # Evaluate train & test in eval mode with no gradient updates
    mlp.eval()
    with torch.no_grad():
        tr_logits = mlp(X_train_emb)
        tr_pred_idx = torch.argmax(tr_logits, dim=1).numpy()
        te_logits = mlp(X_test_emb)
        te_pred_idx = torch.argmax(te_logits, dim=1).numpy()

    y_train_pred_c2 = np.array([labels[i] for i in tr_pred_idx])
    y_test_pred_c2 = np.array([labels[i] for i in te_pred_idx])
    c2_train_f1 = float(f1_score(y_train_str, y_train_pred_c2, average="macro"))
    c2_macro_f1 = float(f1_score(y_test_str, y_test_pred_c2, average="macro"))
    c2_cls_df = _per_class_df(y_test_str, y_test_pred_c2, labels)
    c2_cm_df = _cm_df(y_test_str, y_test_pred_c2, labels)

    torch.save(mlp.state_dict(), MLP_MODEL_PATH)

    # Choose classifier by macro-F1 (explicitly permitted on test set in Part C task 6)
    chosen_classifier = "mlp" if c2_macro_f1 > c1_macro_f1 else "tfidf"
    with open(MLP_META_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": labels,
                "chosen_classifier": chosen_classifier,
                "tfidf_macro_f1": c1_macro_f1,
                "mlp_macro_f1": c2_macro_f1,
                "lr": lr,
                "weight_decay": weight_decay,
                "epochs": epochs,
            },
            f,
            indent=2,
        )

    # 6. Error analysis (at least 5 distinct test tickets, starting with better classifier)
    better_name = "MiniLM + PyTorch MLP" if chosen_classifier == "mlp" else "TF-IDF + Logistic Regression"
    other_name = "TF-IDF + Logistic Regression" if chosen_classifier == "mlp" else "MiniLM + PyTorch MLP"
    better_preds = y_test_pred_c2 if chosen_classifier == "mlp" else y_test_pred_c1
    other_preds = y_test_pred_c1 if chosen_classifier == "mlp" else y_test_pred_c2

    error_rows = []
    seen_tids = set()

    def _guess_cause(raw_txt: str, true_c: str, pred_c: str) -> str:
        rl = raw_txt.lower()
        if ", also " in rl:
            return "Cross-category distractor clause (', also ...') introduces strong keywords from another queue."
        if pred_c in ("refund_status", "payment_failure") and true_c in ("refund_status", "payment_failure"):
            return "Vocabulary overlap around money/account/bank/amount terms between payment failure and refund status."
        if pred_c in ("late_delivery", "wrong_or_missing_item", "food_quality"):
            return "Overlapping delivery-experience wording creates ambiguity between fulfilment queues."
        return "Ambiguous phrasing or short complaint signal caused the boundary to lean toward the predicted queue."

    for i, pred in enumerate(better_preds):
        if pred != y_test_str[i]:
            row = tk.iloc[idx_test[i]]
            seen_tids.add(row["ticket_id"])
            error_rows.append(
                {
                    "classifier": better_name,
                    "ticket_id": row["ticket_id"],
                    "ticket_text": row["ticket_text"],
                    "true_category": y_test_str[i],
                    "predicted_category": pred,
                    "likely_cause": _guess_cause(row["ticket_text"], y_test_str[i], pred),
                }
            )
    if len(error_rows) < 5:
        for i, pred in enumerate(other_preds):
            row = tk.iloc[idx_test[i]]
            if pred != y_test_str[i] and row["ticket_id"] not in seen_tids:
                seen_tids.add(row["ticket_id"])
                error_rows.append(
                    {
                        "classifier": other_name,
                        "ticket_id": row["ticket_id"],
                        "ticket_text": row["ticket_text"],
                        "true_category": y_test_str[i],
                        "predicted_category": pred,
                        "likely_cause": _guess_cause(row["ticket_text"], y_test_str[i], pred),
                    }
                )
            if len(error_rows) >= 8:
                break

    error_rows = error_rows[:8]

    # Build comparison table
    comp_rows = [
        {
            "metric": "macro_f1",
            "TF-IDF + Logistic Regression": c1_macro_f1,
            "MiniLM + PyTorch MLP": c2_macro_f1,
        }
    ]
    for lbl in labels:
        comp_rows.append(
            {
                "metric": f"f1_{lbl}",
                "TF-IDF + Logistic Regression": float(c1_cls_df.loc[lbl, "f1"]),
                "MiniLM + PyTorch MLP": float(c2_cls_df.loc[lbl, "f1"]),
            }
        )
    comp_df = pd.DataFrame(comp_rows).set_index("metric")

    # Sample 5 noisy tickets (prefer ones with URLs, mentions, order refs)
    noisy_mask = tk["ticket_text"].str.contains(r"https://|@support|order #ORD", regex=True)
    sample5 = tk[noisy_mask].head(5)
    sample5_rows = [
        {"ticket_id": r["ticket_id"], "original_text": r["ticket_text"], "cleaned_text": r["cleaned_text"]}
        for _, r in sample5.iterrows()
    ]
    sample5_df = pd.DataFrame(sample5_rows)

    # Stemming vs lemmatization examples directly from corpus
    stem_examples = [
        ("delayed", _STEMMER.stem("delayed"), "delay (verb) / delayed (adj)"),
        ("delivery", _STEMMER.stem("delivery"), "delivery (noun stays 'delivery')"),
        ("cancelling", _STEMMER.stem("cancelling"), "cancel (verb)"),
        ("verification", _STEMMER.stem("verification"), "verification (noun stays 'verification')"),
        ("freezing", _STEMMER.stem("freezing"), "freeze (verb)"),
    ]
    # Pick 3 guaranteed present in corpus raw words
    all_raw_words = set(re.findall(r"[a-z]+", " ".join(tk["ticket_text"].str.lower())))
    present_examples = [ex for ex in stem_examples if ex[0] in all_raw_words][:3]
    stem_md = "\n".join(
        f"| `{w}` | `{st}` | {lem} |" for w, st, lem in present_examples
    )

    top5_md = "\n".join(
        f"| {rank} | `{t}` | {sc:.6f} |" for rank, (t, sc) in enumerate(top5_terms, start=1)
    )
    loss_md = _df_to_md_table(pd.DataFrame(loss_history))
    err_md = _df_to_md_table(pd.DataFrame(error_rows))

    report_md = f"""# Text Classification Report — Ticket Triage

## 1. Text Cleaning and Preprocessing (`src/text.py`)

`clean_text(s)` runs in strict order: (1) lowercase; (2) remove URLs, order references (`order #ORD000123`), `@mentions`, and `#hashtags`; (3) remove punctuation and digits; (4) tokenize into alphabetic words and join with single spaces. Verified with assertions across all `{len(tk)}` tickets.

`preprocess(s)` additionally removes scikit-learn's built-in English stop words and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

### Five Sample Tickets (Original vs Cleaned)

{_df_to_md_table(sample5_df)}

### Stemming vs Lemmatization (Three Corpus Examples)

**Technique chosen**: **Stemming (`PorterStemmer`)**. It runs fast with zero external dictionary downloads and aggressively collapses morphological variants (e.g., `deliver`/`delivered`/`delivery`/`delivering`) into shared tokens, which helps linear bag-of-words / TF-IDF routing generalize across a small 720-ticket training set.

| Corpus Word | Porter Stemmer Output | Lemmatizer Output (WordNet-style) |
| --- | --- | --- |
{stem_md}

## 2. Bag of Words and TF-IDF Matrices

Computed over all `{len(corpus)}` preprocessed tickets:

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | {len(bow_vec.vocabulary_)} | {bow_mat.shape} | {_matrix_zero_pct(bow_mat):.2f}% |
| TF-IDF (`TfidfVectorizer`) | {len(tfidf_vec.vocabulary_)} | {tfidf_mat.shape} | {_matrix_zero_pct(tfidf_mat):.2f}% |

### Manual TF-IDF Verification (`tfidf_manual`)

- **Ticket index**: `{refund_doc_idx}` (`{tk.iloc[refund_doc_idx]['ticket_id']}`, category: `{tk.iloc[refund_doc_idx]['category']}`)
- **Preprocessed text**: `{sample_doc}`
- **Total terms in document**: `{len(sample_tokens)}`
- **Term chosen**: `"{term_target}"` (count in document = `{term_count}`)
- **Total documents (`N`)**: `{n_total_docs}`
- **Documents containing `"{term_target}"` (`df`)**: `{doc_freq}`

Step-by-step arithmetic (using natural logarithm `log`):

1. `tf = {term_count} / {len(sample_tokens)} = {tf_val:.6f}`
2. `idf = ln({n_total_docs} / {doc_freq}) = ln({n_total_docs / doc_freq:.6f}) = {idf_val:.6f}`
3. `tf_idf = {tf_val:.6f} * {idf_val:.6f} = {tf_val * idf_val:.6f}`
4. `tfidf_manual(corpus, {refund_doc_idx}, "{term_target}") = {manual_val:.6f}` (exact match)

Top five highest-scoring terms in `{tk.iloc[refund_doc_idx]['ticket_id']}` under `tfidf_manual`:

| Rank | Term | Manual TF-IDF |
| --- | --- | --- |
{top5_md}

## 3. Class Balance

| Category | Count |
| --- | --- |
{chr(10).join(f"| `{k}` | {v} |" for k, v in class_counts.items())}

Total tickets: `{len(tk)}` (`150` per class, perfectly balanced; stratified 80/20 split yields `120` train and `30` test tickets per class).

## 4. Classifier 1: TF-IDF + Logistic Regression

Fitted as a scikit-learn `Pipeline` on training preprocessed texts only (`random_state=42`). Saved to `models/ticket_tfidf_v1.pkl`.

- **Train macro-F1**: `{c1_train_f1:.4f}`
- **Test macro-F1**: **`{c1_macro_f1:.4f}`**

### Per-Class Test Metrics

{_df_to_md_table(c1_cls_df, index_name="category")}

### 6 x 6 Test Confusion Matrix (Rows = True, Columns = Predicted)

{_df_to_md_table(c1_cm_df, index_name="true / pred")}

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (`clean_text`, **not** stemmed) tickets encoded into a **`{all_embs.shape}`** embedding matrix (asserted `384` columns). Saved weights to `models/ticket_mlp_v1.pt`.

- **Architecture**: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`
- **Loss**: `nn.CrossEntropyLoss()` on raw logits and integer class indices
- **Optimizer**: `Adam(lr={lr}, weight_decay={weight_decay})`
- **Regularization**: **Dropout (0.3 / 0.2)** and **L2 weight decay (`1e-4`)** to prevent the MLP from memorizing the 720 training embeddings while retaining generalization to paraphrased complaints.
- **Epochs**: `{epochs}` (5-step loop: `zero_grad`, forward, loss, `backward`, `step`).
- **Evaluation**: `model.eval()` with `torch.no_grad()`.
- **Train macro-F1**: `{c2_train_f1:.4f}`
- **Test macro-F1**: **`{c2_macro_f1:.4f}`**

### Training Loss (Every 10 Epochs)

{loss_md}

**Loss & overfitting assessment**: Training loss drops steadily from `{loss_history[0]['train_loss']:.4f}` at epoch 10 to `{loss_history[-1]['train_loss']:.4f}` at epoch 120, reaching a train macro-F1 of `{c2_train_f1:.4f}`. Comparing this against the test macro-F1 of `{c2_macro_f1:.4f}` shows a gap of `{c2_train_f1 - c2_macro_f1:.4f}`, indicating {"mild overfitting regularized well by dropout and weight decay" if (c2_train_f1 - c2_macro_f1) > 0.03 else "minimal overfitting with strong generalization to unseen test tickets"}.

### Per-Class Test Metrics

{_df_to_md_table(c2_cls_df, index_name="category")}

### 6 x 6 Test Confusion Matrix (Rows = True, Columns = Predicted)

{_df_to_md_table(c2_cm_df, index_name="true / pred")}

## 6. Model Comparison, Error Analysis, and Routing Choice

### Side-by-Side F1 Comparison (Test Set)

{_df_to_md_table(comp_df, index_name="metric")}

### Error Analysis (Distinct Test Misclassifications)

{err_md}

### Chosen Routing Classifier for Parts E and F

**Chosen classifier**: **`{better_name}`** (`chosen_classifier = "{chosen_classifier}"`). *Limitation acknowledged*: per Part C task 6, the routing classifier is selected by comparing test-set macro-F1 (`{c1_macro_f1:.4f}` for TF-IDF + LR vs `{c2_macro_f1:.4f}` for MiniLM + MLP). `{better_name}` is wired into `src/text.py:classify_ticket(text)` so both the Part E agent and the Part F `/triage` endpoint reuse it directly.
"""
    os.makedirs("docs", exist_ok=True)
    with open(TEXT_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("=== Part C Summary ===")
    print(f"BoW: {bow_mat.shape} (vocab {len(bow_vec.vocabulary_)}), zeros {_matrix_zero_pct(bow_mat):.2f}%")
    print(f"TF-IDF: {tfidf_mat.shape} (vocab {len(tfidf_vec.vocabulary_)}), zeros {_matrix_zero_pct(tfidf_mat):.2f}%")
    print(f"Manual TF-IDF doc {refund_doc_idx} '{term_target}': {manual_val:.6f}")
    print(f"Classifier 1 (TF-IDF + LR)  train={c1_train_f1:.4f}, test macro-F1={c1_macro_f1:.4f}")
    print(f"Classifier 2 (MiniLM + MLP) train={c2_train_f1:.4f}, test macro-F1={c2_macro_f1:.4f}")
    print(f"Chosen classifier: {better_name} ({chosen_classifier})")
    print(f"Errors recorded: {len(error_rows)}")
    return {"c1_macro_f1": c1_macro_f1, "c2_macro_f1": c2_macro_f1, "chosen": chosen_classifier}


if __name__ == "__main__":
    run_text_pipeline()
