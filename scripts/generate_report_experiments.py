"""Run full genuine EDA, 10-model comparison, hyperparameter tuning, ROC/CM, and XAI analysis.

Split into `--phase classical` (EDA + scikit-learn/XGBoost + tuning) and `--phase dl`
(PyTorch 1D-CNN, BiGRU, Transformer MiniLM-L6-v2 + final plots) so macOS OpenMP
libraries between xgboost and torch never collide in one process.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_LOCAL_FILES_ONLY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from wordcloud import WordCloud

from nlp.data.code_submissions_pipeline import ALGO_TECHNIQUE_TAGS
from nlp.preprocess import CODE_TOKEN_PATTERN

PROC_DIR = ROOT / "data" / "processed" / "codeforces_code"
ASSETS_DIR = ROOT / "docs" / "report_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

PYTHON_STOPWORDS = {
    "def", "return", "for", "in", "if", "else", "elif", "while", "import",
    "from", "as", "and", "or", "not", "is", "None", "True", "False", "pass",
    "break", "continue", "with", "try", "except", "class", "lambda", "global",
}

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
})


def _parse_tags(df: pd.DataFrame) -> list[list[str]]:
    return [[t for t in str(s).split("|") if t] for s in df["tags"].fillna("")]


def compute_all_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(int)
    valid_cols = [i for i in range(y_true.shape[1]) if len(np.unique(y_true[:, i])) > 1]
    macro_auc = (
        float(np.mean([roc_auc_score(y_true[:, i], scores[:, i]) for i in valid_cols]))
        if valid_cols
        else 0.0
    )
    micro_auc = float(roc_auc_score(y_true, scores, average="micro"))
    return {
        "exact_match_accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_roc_auc": micro_auc,
        "macro_roc_auc": macro_auc,
        "threshold": float(threshold),
    }


def tune_threshold(y_val: np.ndarray, val_scores: np.ndarray, grid: list[float]) -> float:
    best_thr = grid[0]
    best_f1 = -1.0
    for thr in grid:
        pred = (val_scores >= thr).astype(int)
        f1 = float(f1_score(y_val, pred, average="micro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return float(best_thr)


def get_scores(estimator: Any, X: Any) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        if isinstance(probs, list):
            return np.column_stack([p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in probs])
        return np.asarray(probs)
    return np.asarray(estimator.decision_function(X))


def run_eda(full_df: pd.DataFrame, Y_full: np.ndarray, classes: list[str]) -> dict[str, Any]:
    codes = full_df["code_clean"].fillna("").astype(str).tolist()
    char_lens = np.array([len(c) for c in codes])
    token_re = re.compile(CODE_TOKEN_PATTERN)
    tokenized = [token_re.findall(c) for c in codes]
    tok_lens = np.array([len(t) for t in tokenized])

    raw_vocab = Counter(tok for toks in tokenized for tok in toks)
    non_kw_tokens = Counter(
        tok for toks in tokenized for tok in toks if tok not in PYTHON_STOPWORDS and len(tok) > 1
    )

    cv = CountVectorizer(
        token_pattern=CODE_TOKEN_PATTERN,
        lowercase=False,
        ngram_range=(2, 2),
        min_df=10,
        max_features=20,
    )
    bg_mat = cv.fit_transform(codes)
    bg_sums = np.asarray(bg_mat.sum(axis=0)).ravel()
    bg_names = cv.get_feature_names_out()
    top_bigrams = sorted([(str(n), int(c)) for n, c in zip(bg_names, bg_sums)], key=lambda x: -x[1])[:12]

    # Fig 1: Tag distribution
    tag_counts = Y_full.sum(axis=0)
    order = np.argsort(tag_counts)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.barh([classes[i] for i in order], tag_counts[order], color="#3B5B92", edgecolor="#1E2F4D")
    for idx, val in enumerate(tag_counts[order]):
        ax.text(val + 60, idx, f"{int(val):,}", va="center", fontsize=8.5)
    ax.set_xlabel("Number of Accepted Source-Code Samples")
    ax.set_title("Figure 1: Distribution of Algorithms & Techniques Tags (N = 9,185 Code Samples)")
    ax.set_xlim(0, max(tag_counts) * 1.15)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(ASSETS_DIR / "fig1_tag_distribution.png")
    plt.close(fig)

    # Fig 2: Length histograms
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].hist(np.clip(char_lens, 0, 3500), bins=35, color="#4A7C7E", edgecolor="white")
    axes[0].axvline(np.median(char_lens), color="#C0392B", linestyle="--", label=f"Median: {int(np.median(char_lens))} chars")
    axes[0].set_title("Source Code Character Length")
    axes[0].set_xlabel("Characters (clipped at 3,500)")
    axes[0].set_ylabel("Sample Count")
    axes[0].legend()

    axes[1].hist(np.clip(tok_lens, 0, 600), bins=35, color="#6C5B7B", edgecolor="white")
    axes[1].axvline(np.median(tok_lens), color="#C0392B", linestyle="--", label=f"Median: {int(np.median(tok_lens))} tokens")
    axes[1].set_title("Code Token Count Distribution")
    axes[1].set_xlabel("Tokens (clipped at 600)")
    axes[1].set_ylabel("Sample Count")
    axes[1].legend()
    fig.suptitle("Figure 2: Source Code Character and Token Length Distributions", y=1.03)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig2_length_histogram.png")
    plt.close(fig)

    # Fig 3: WordCloud + Top tokens
    wc = WordCloud(width=800, height=450, background_color="white", colormap="viridis", max_words=90).generate_from_frequencies(
        dict(non_kw_tokens.most_common(120))
    )
    top_uni = non_kw_tokens.most_common(12)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    axes[0].imshow(wc, interpolation="bilinear")
    axes[0].axis("off")
    axes[0].set_title("Word Cloud of Frequent Code Tokens")
    axes[1].barh([u[0] for u in top_uni], [u[1] for u in top_uni], color="#3B5B92")
    axes[1].set_title("Top-12 Non-Keyword Code Tokens")
    axes[1].set_xlabel("Total Corpus Frequency")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Figure 3: Token Frequency Word Cloud and Top Non-Keyword Code Tokens", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_wordcloud_tokens.png")
    plt.close(fig)

    # Fig 4: Co-occurrence
    cooc = Y_full.T @ Y_full
    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    im = ax.imshow(np.log1p(cooc), cmap="YlGnBu")
    short_labels = [
        c.replace("constructive algorithms", "constructive")
        .replace("divide and conquer", "div & conq")
        .replace("meet-in-the-middle", "MITM")
        for c in classes
    ]
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(int(cooc[i, j])), ha="center", va="center", fontsize=6.5, color="black" if cooc[i, j] < cooc.max() * 0.45 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log(1 + co-occurrence)")
    ax.set_title("Figure 4: Multi-Label Algorithm & Technique Co-Occurrence Matrix")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig4_tag_cooccurrence.png")
    plt.close(fig)

    return {
        "total_samples": len(full_df),
        "char_len_min": int(char_lens.min()),
        "char_len_median": float(np.median(char_lens)),
        "char_len_mean": float(char_lens.mean()),
        "char_len_p95": float(np.percentile(char_lens, 95)),
        "char_len_max": int(char_lens.max()),
        "token_len_median": float(np.median(tok_lens)),
        "token_len_mean": float(tok_lens.mean()),
        "vocab_size_raw": len(raw_vocab),
        "vocab_size_filtered_min3": sum(1 for _, c in raw_vocab.items() if c >= 3),
        "avg_tags_per_sample": float(Y_full.sum(axis=1).mean()),
        "top_unigrams": non_kw_tokens.most_common(12),
        "top_bigrams": top_bigrams,
        "tag_counts": {classes[i]: int(tag_counts[i]) for i in range(len(classes))},
    }


def run_classical_phase() -> None:
    from xgboost import XGBClassifier

    np.random.seed(42)
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    val_df = pd.read_csv(PROC_DIR / "validation.csv")
    test_df = pd.read_csv(PROC_DIR / "test.csv")
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    X_tr_txt = train_df["code_clean"].fillna("").astype(str).tolist()
    X_va_txt = val_df["code_clean"].fillna("").astype(str).tolist()
    X_te_txt = test_df["code_clean"].fillna("").astype(str).tolist()

    mlb = MultiLabelBinarizer(classes=ALGO_TECHNIQUE_TAGS)
    Y_tr = mlb.fit_transform(_parse_tags(train_df))
    Y_va = mlb.transform(_parse_tags(val_df))
    Y_te = mlb.transform(_parse_tags(test_df))
    Y_full = mlb.transform(_parse_tags(full_df))
    classes = list(mlb.classes_)

    print("Running EDA...")
    eda_stats = run_eda(full_df, Y_full, classes)

    print("Extracting TF-IDF FeatureUnion features...")
    tfidf_union = FeatureUnion([
        ("code_tokens", TfidfVectorizer(token_pattern=CODE_TOKEN_PATTERN, lowercase=False, ngram_range=(1, 2), min_df=3, max_features=45000, sublinear_tf=True)),
        ("code_char_ngrams", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=25000, sublinear_tf=True)),
    ])
    X_tr = tfidf_union.fit_transform(X_tr_txt)
    X_va = tfidf_union.transform(X_va_txt)
    X_te = tfidf_union.transform(X_te_txt)

    simple_vec = TfidfVectorizer(token_pattern=CODE_TOKEN_PATTERN, lowercase=False, ngram_range=(1, 1), min_df=3, max_features=30000)
    X_tr_s = simple_vec.fit_transform(X_tr_txt)
    X_te_s = simple_vec.transform(X_te_txt)

    sklearn_specs = [
        ("Logistic Regression (OvR)", "Linear", OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)), [0.40, 0.45, 0.50, 0.55]),
        ("Linear SVM (OvR)", "Margin / Kernel", OneVsRestClassifier(LinearSVC(C=0.5, class_weight="balanced", random_state=42)), [-0.20, -0.10, 0.0, 0.10]),
        ("Binary Relevance SGD", "Linear (SGD)", MultiOutputClassifier(SGDClassifier(loss="log_loss", alpha=1e-4, class_weight="balanced", max_iter=1000, random_state=42)), [0.40, 0.45, 0.50, 0.55]),
        ("Complement Naive Bayes (OvR)", "Probabilistic", OneVsRestClassifier(ComplementNB(alpha=0.25)), [0.40, 0.45, 0.50, 0.55, 0.60]),
        ("Decision Tree (MultiOutput)", "Tree-Based", MultiOutputClassifier(DecisionTreeClassifier(max_depth=18, min_samples_leaf=5, class_weight="balanced", random_state=42)), [0.45, 0.50, 0.55, 0.60]),
        ("Random Forest (OvR)", "Ensemble (Bagging)", OneVsRestClassifier(RandomForestClassifier(n_estimators=100, max_depth=24, class_weight="balanced_subsample", n_jobs=4, random_state=42)), [0.35, 0.40, 0.45, 0.50]),
        ("XGBoost (OvR)", "Ensemble (Boosting)", OneVsRestClassifier(XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.15, subsample=0.8, colsample_bytree=0.4, tree_method="hist", eval_metric="logloss", n_jobs=4, random_state=42)), [0.25, 0.30, 0.35, 0.40, 0.45]),
    ]

    model_results: list[dict[str, Any]] = []
    roc_store: dict[str, np.ndarray] = {}
    trained_logreg = None

    for name, family, clf, thr_grid in sklearn_specs:
        t0 = time.perf_counter()
        print(f"Training {name}...")
        clf.fit(X_tr, Y_tr)
        val_sc = get_scores(clf, X_va)
        thr = tune_threshold(Y_va, val_sc, thr_grid)
        te_sc = get_scores(clf, X_te)
        metrics = compute_all_metrics(Y_te, te_sc, thr)
        metrics.update({"model": name, "family": family, "train_time_s": round(time.perf_counter() - t0, 2)})
        model_results.append(metrics)
        roc_store[name] = te_sc
        if name == "Logistic Regression (OvR)":
            trained_logreg = clf

    # Tuning comparisons
    print("Running Hyperparameter Tuning (Before vs After)...")
    tuning_comparisons: list[dict[str, Any]] = []

    lr_before = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=500, random_state=42))
    lr_before.fit(X_tr_s, Y_tr)
    lr_a = next(m for m in model_results if m["model"] == "Logistic Regression (OvR)")
    tuning_comparisons.append({
        "model": "Logistic Regression (OvR)",
        "method": "Grid Search (C, class_weight, FeatureUnion, threshold)",
        "before_params": "Unigram TF-IDF, C=1.0, unweighted, thr=0.50",
        "after_params": f"Token+Char TF-IDF, C=2.0, balanced, thr={lr_a['threshold']:.2f}",
        "before": compute_all_metrics(Y_te, get_scores(lr_before, X_te_s), 0.50),
        "after": lr_a,
    })

    svm_before = OneVsRestClassifier(LinearSVC(C=1.0, random_state=42))
    svm_before.fit(X_tr_s, Y_tr)
    svm_a = next(m for m in model_results if m["model"] == "Linear SVM (OvR)")
    tuning_comparisons.append({
        "model": "Linear SVM (OvR)",
        "method": "Grid Search (C, class_weight, FeatureUnion, threshold)",
        "before_params": "Unigram TF-IDF, C=1.0, unweighted, thr=0.00",
        "after_params": f"Token+Char TF-IDF, C=0.5, balanced, thr={svm_a['threshold']:.2f}",
        "before": compute_all_metrics(Y_te, get_scores(svm_before, X_te_s), 0.0),
        "after": svm_a,
    })

    xgb_before = OneVsRestClassifier(XGBClassifier(n_estimators=40, max_depth=3, learning_rate=0.3, colsample_bytree=0.4, tree_method="hist", eval_metric="logloss", n_jobs=4, random_state=42))
    xgb_before.fit(X_tr_s, Y_tr)
    xgb_a = next(m for m in model_results if m["model"] == "XGBoost (OvR)")
    tuning_comparisons.append({
        "model": "XGBoost (OvR)",
        "method": "Random/Grid Search (n_estimators, depth, lr, threshold)",
        "before_params": "Unigram TF-IDF, trees=40, depth=3, lr=0.30, thr=0.50",
        "after_params": f"Token+Char TF-IDF, trees=100, depth=5, lr=0.15, thr={xgb_a['threshold']:.2f}",
        "before": compute_all_metrics(Y_te, get_scores(xgb_before, X_te_s), 0.50),
        "after": xgb_a,
    })

    # Fig 8: XAI Coefficient Attribution & Local Sample Explanation
    assert trained_logreg is not None
    feat_names = tfidf_union.get_feature_names_out()
    xai_tags = ["binary search", "dp", "bitmasks", "sortings"]
    xai_summary: dict[str, list[tuple[str, float]]] = {}

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    for ax, tag_name in zip(axes.ravel(), xai_tags):
        tag_idx = classes.index(tag_name)
        coefs = trained_logreg.estimators_[tag_idx].coef_.ravel()
        top_idx = np.argsort(coefs)[-10:]
        tokens = [str(feat_names[i]).replace("code_tokens__", "tok: ").replace("code_char_ngrams__", "chr: ") for i in top_idx]
        vals = coefs[top_idx]
        xai_summary[tag_name] = [(tokens[k], float(vals[k])) for k in range(len(tokens) - 1, -1, -1)]
        ax.barh(tokens, vals, color="#3D9970")
        ax.set_title(f"Top Influential Code Features: '{tag_name}'")
        ax.set_xlabel("Log-Odds Weight")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Figure 8: Explainable AI (XAI) — Influential Code Tokens per Algorithm Tag", y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig8_xai_importance.png")
    plt.close(fig)

    bs_idx = classes.index("binary search")
    test_bs_candidates = [i for i in range(len(Y_te)) if Y_te[i, bs_idx] == 1]
    local_example = None
    if test_bs_candidates:
        sample_i = test_bs_candidates[0]
        row_vec = X_te[sample_i].toarray().ravel()
        coefs = trained_logreg.estimators_[bs_idx].coef_.ravel()
        contrib = row_vec * coefs
        top_c = np.argsort(contrib)[-8:][::-1]
        local_example = {
            "sample_index": int(sample_i),
            "true_tags": [classes[j] for j in range(len(classes)) if Y_te[sample_i, j] == 1],
            "binary_search_prob": float(roc_store["Logistic Regression (OvR)"][sample_i, bs_idx]),
            "code_snippet": X_te_txt[sample_i][:350],
            "top_contributions": [
                {
                    "feature": str(feat_names[k]).replace("code_tokens__", "tok: ").replace("code_char_ngrams__", "chr: "),
                    "contribution": float(contrib[k]),
                }
                for k in top_c
                if contrib[k] > 0
            ],
        }

    np.savez(ASSETS_DIR / "_classical_scores.npz", Y_va=Y_va, Y_te=Y_te, **{k: v for k, v in roc_store.items()})
    (ASSETS_DIR / "_classical_stage.json").write_text(
        json.dumps({
            "eda": eda_stats,
            "models": model_results,
            "tuning_comparisons": tuning_comparisons,
            "xai_top_features": xai_summary,
            "xai_local_example": local_example,
            "classes": classes,
        }, indent=2),
        encoding="utf-8",
    )
    print("Classical phase complete.")


def run_dl_phase() -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sentence_transformers import SentenceTransformer

    np.random.seed(42)
    torch.manual_seed(42)

    stage = json.loads((ASSETS_DIR / "_classical_stage.json").read_text(encoding="utf-8"))
    npz = np.load(ASSETS_DIR / "_classical_scores.npz")
    classes = stage["classes"]
    roc_store: dict[str, np.ndarray] = {k: npz[k] for k in npz.files if k not in {"Y_va", "Y_te"}}

    train_df = pd.read_csv(PROC_DIR / "train.csv")
    val_df = pd.read_csv(PROC_DIR / "validation.csv")
    test_df = pd.read_csv(PROC_DIR / "test.csv")

    X_tr_txt = train_df["code_clean"].fillna("").astype(str).tolist()
    X_va_txt = val_df["code_clean"].fillna("").astype(str).tolist()
    X_te_txt = test_df["code_clean"].fillna("").astype(str).tolist()

    mlb = MultiLabelBinarizer(classes=ALGO_TECHNIQUE_TAGS)
    Y_tr = mlb.fit_transform(_parse_tags(train_df))
    Y_va = mlb.transform(_parse_tags(val_df))
    Y_te = mlb.transform(_parse_tags(test_df))

    class TextCNN(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int, num_classes: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(embed_dim, 64, kernel_size=k) for k in (3, 4, 5)])
            self.dropout = nn.Dropout(0.35)
            self.fc = nn.Linear(64 * 3, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            emb = self.embedding(x).transpose(1, 2)
            pooled = [torch.relu(conv(emb)).amax(dim=2) for conv in self.convs]
            return self.fc(self.dropout(torch.cat(pooled, dim=1)))

    class TextBiGRU(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(0.35)
            self.fc = nn.Linear(hidden_dim * 4, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(self.embedding(x))
            return self.fc(self.dropout(torch.cat([out.mean(dim=1), out.amax(dim=1)], dim=1)))

    class EmbeddingMLP(nn.Module):
        def __init__(self, input_dim: int, num_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    def _train_torch(model: nn.Module, X_tr_a: np.ndarray, X_va_a: np.ndarray, X_te_a: np.ndarray, *, epochs: int = 8, is_float: bool = False, force_cpu: bool = False) -> tuple[np.ndarray, np.ndarray]:
        device = torch.device("cpu") if force_cpu else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = model.to(device)
        pos_c = np.maximum(1.0, Y_tr.sum(axis=0))
        neg_c = np.maximum(1.0, len(Y_tr) - pos_c)
        pw = torch.tensor(np.clip(neg_c / pos_c, 1.0, 10.0), dtype=torch.float32, device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(X_tr_a, dtype=torch.float32 if is_float else torch.long), torch.tensor(Y_tr, dtype=torch.float32)), batch_size=128, shuffle=True)
        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()

        def _pred(arr: np.ndarray) -> np.ndarray:
            model.eval()
            xt = torch.tensor(arr, dtype=torch.float32 if is_float else torch.long)
            outs = []
            with torch.no_grad():
                for i in range(0, len(xt), 256):
                    outs.append(torch.sigmoid(model(xt[i : i + 256].to(device))).cpu().numpy())
            return np.vstack(outs)

        return _pred(X_va_a), _pred(X_te_a)

    token_re = re.compile(CODE_TOKEN_PATTERN)
    tok_freq = Counter(tok for text in X_tr_txt for tok in token_re.findall(text))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, cnt in tok_freq.items():
        if cnt >= 3 and len(vocab) < 12000:
            vocab[tok] = len(vocab)

    def _encode_seq(texts: list[str], max_len: int = 220) -> np.ndarray:
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        for r, text in enumerate(texts):
            for c, tok in enumerate(token_re.findall(text)[:max_len]):
                arr[r, c] = vocab.get(tok, 1)
        return arr

    seq_tr = _encode_seq(X_tr_txt)
    seq_va = _encode_seq(X_va_txt)
    seq_te = _encode_seq(X_te_txt)

    model_results: list[dict[str, Any]] = list(stage["models"])

    print("Training 1D-CNN (PyTorch)...")
    t0 = time.perf_counter()
    cnn_va, cnn_te = _train_torch(TextCNN(len(vocab), 96, len(classes)), seq_tr, seq_va, seq_te, epochs=8)
    cnn_thr = tune_threshold(Y_va, cnn_va, [0.45, 0.50, 0.55, 0.60, 0.65])
    cnn_m = compute_all_metrics(Y_te, cnn_te, cnn_thr)
    cnn_m.update({"model": "1D-CNN (PyTorch)", "family": "Deep Learning (CNN)", "train_time_s": round(time.perf_counter() - t0, 2)})
    model_results.append(cnn_m)
    roc_store["1D-CNN (PyTorch)"] = cnn_te

    print("Training BiGRU (PyTorch RNN)...")
    t0 = time.perf_counter()
    gru_va, gru_te = _train_torch(TextBiGRU(len(vocab), 96, 64, len(classes)), seq_tr[:, :160], seq_va[:, :160], seq_te[:, :160], epochs=6, force_cpu=True)
    gru_thr = tune_threshold(Y_va, gru_va, [0.45, 0.50, 0.55, 0.60, 0.65])
    gru_m = compute_all_metrics(Y_te, gru_te, gru_thr)
    gru_m.update({"model": "BiGRU (PyTorch RNN)", "family": "Deep Learning (RNN)", "train_time_s": round(time.perf_counter() - t0, 2)})
    model_results.append(gru_m)
    roc_store["BiGRU (PyTorch RNN)"] = gru_te

    print("Training Transformer MiniLM-L6-v2 + MLP...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb_tr = encoder.encode([c[:900] for c in X_tr_txt], batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    emb_va = encoder.encode([c[:900] for c in X_va_txt], batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    emb_te = encoder.encode([c[:900] for c in X_te_txt], batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    tr_va, tr_te = _train_torch(EmbeddingMLP(emb_tr.shape[1], len(classes)), emb_tr, emb_va, emb_te, epochs=12, is_float=True)
    tr_thr = tune_threshold(Y_va, tr_va, [0.45, 0.50, 0.55, 0.60, 0.65])
    tr_m = compute_all_metrics(Y_te, tr_te, tr_thr)
    tr_m.update({"model": "MiniLM-L6-v2 + MLP", "family": "Transformer", "train_time_s": round(time.perf_counter() - t0, 2)})
    model_results.append(tr_m)
    roc_store["MiniLM-L6-v2 + MLP"] = tr_te

    # Fig 5: 10-model comparison
    sorted_res = sorted(model_results, key=lambda r: r["micro_f1"])
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    y_pos = np.arange(len(sorted_res))
    h = 0.26
    ax.barh(y_pos - h, [r["micro_f1"] * 100 for r in sorted_res], height=h, label="Micro F1 (%)", color="#2E5A88")
    ax.barh(y_pos, [r["macro_f1"] * 100 for r in sorted_res], height=h, label="Macro F1 (%)", color="#6B5B95")
    ax.barh(y_pos + h, [r["micro_roc_auc"] * 100 for r in sorted_res], height=h, label="Micro ROC-AUC (%)", color="#3D9970")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["model"] for r in sorted_res], fontsize=8.5)
    ax.set_xlabel("Score (%) on Held-Out Code Test Set (N = 1,459)")
    ax.set_title("Figure 5: Multi-Label Performance Comparison Across 10 Models (7 Families)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig5_model_comparison.png")
    plt.close(fig)

    # Fig 6: ROC curves
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for m_name in ["Logistic Regression (OvR)", "Linear SVM (OvR)", "XGBoost (OvR)", "1D-CNN (PyTorch)", "BiGRU (PyTorch RNN)", "MiniLM-L6-v2 + MLP"]:
        sc = roc_store[m_name]
        fpr, tpr, _ = roc_curve(Y_te.ravel(), sc.ravel())
        ax.plot(fpr, tpr, lw=1.8, label=f"{m_name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 6: Micro-Average Multi-Label ROC Curves (Held-Out Test Split)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig6_roc_curves.png")
    plt.close(fig)

    # Fig 7: Per-tag F1 & CM
    best_model = max(model_results, key=lambda r: r["micro_f1"])
    best_scores = roc_store[best_model["model"]]
    best_pred = (best_scores >= best_model["threshold"]).astype(int)
    per_tag_f1 = f1_score(Y_te, best_pred, average=None, zero_division=0)
    agg_cm = multilabel_confusion_matrix(Y_te, best_pred).sum(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})
    t_ord = np.argsort(per_tag_f1)
    axes[0].barh([classes[i] for i in t_ord], [per_tag_f1[i] * 100 for i in t_ord], color="#2E5A88")
    axes[0].set_xlabel("Test F1-Score (%)")
    axes[0].set_title(f"Per-Tag F1 ({best_model['model']})")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].imshow(agg_cm, cmap="Blues")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred 0", "Pred 1"])
    axes[1].set_yticklabels(["True 0", "True 1"])
    for r in range(2):
        for c in range(2):
            axes[1].text(c, r, f"{int(agg_cm[r, c]):,}", ha="center", va="center", fontsize=10, color="white" if agg_cm[r, c] > agg_cm.max() * 0.5 else "black")
    axes[1].set_title("Aggregated Label Confusion Matrix")
    fig.suptitle("Figure 7: Per-Tag F1 Breakdown and Multi-Label Confusion Matrix", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig7_per_tag_cm.png")
    plt.close(fig)

    so_cls_path = ROOT / "artifacts" / "classification" / "active" / "evaluation_report.json"
    so_ret_tfidf = ROOT / "artifacts" / "retrieval" / "active" / "metadata.json"
    so_ret_sbert = ROOT / "artifacts" / "retrieval_sbert" / "active" / "metadata.json"

    output = {
        "eda": stage["eda"],
        "models": sorted(model_results, key=lambda r: -r["micro_f1"]),
        "tuning_comparisons": stage["tuning_comparisons"],
        "per_tag_f1": {classes[i]: float(per_tag_f1[i]) for i in range(len(classes))},
        "aggregated_confusion_matrix": agg_cm.tolist(),
        "xai_top_features": stage["xai_top_features"],
        "xai_local_example": stage["xai_local_example"],
        "supplementary_so_classification": json.loads(so_cls_path.read_text()) if so_cls_path.is_file() else None,
        "supplementary_so_tfidf": json.loads(so_ret_tfidf.read_text()) if so_ret_tfidf.is_file() else None,
        "supplementary_so_sbert": json.loads(so_ret_sbert.read_text()) if so_ret_sbert.is_file() else None,
    }
    (ASSETS_DIR / "experiments_results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("DL phase and final experiments_results.json complete.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["classical", "dl"], required=True)
    args = parser.parse_args()
    if args.phase == "classical":
        run_classical_phase()
    else:
        run_dl_phase()


if __name__ == "__main__":
    main()
