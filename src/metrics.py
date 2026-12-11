"""Module 3 - Shared multi-metric evaluation (reused unchanged in Lab 4).

Accuracy is reported but never alone: with 0.17% fraud, predicting 'legitimate' for
everything already gives ~99.8% accuracy, so PR-AUC / F1 / recall are the headline metrics.
"""
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, matthews_corrcoef,
    precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
)


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_proba(model, X: np.ndarray, device="cpu", batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(torch.sigmoid(model(xb)).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- thresholds
def best_f1_threshold(y_true, y_prob) -> float:
    """Pick the decision threshold on the VALIDATION set (never on test)."""
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.nanargmax(f1))]) if len(t) else 0.5


def recall_at_precision(y_true, y_prob, target: float = 0.90) -> float:
    p, r, _ = precision_recall_curve(y_true, y_prob)
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


# ----------------------------------------------------------------------------- main metrics
def compute_metrics(y_true, y_prob, threshold: float = 0.5, precision_target: float = 0.90) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    pf, rf, ff, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fraud": float(pf[0]), "recall_fraud": float(rf[0]), "f1_fraud": float(ff[0]),
        "precision_macro": pm, "recall_macro": rm, "f1_macro": fm,
        "precision_weighted": pw, "recall_weighted": rw, "f1_weighted": fw,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "mcc": matthews_corrcoef(y_true, y_pred),
        f"recall@precision{int(precision_target * 100)}": recall_at_precision(y_true, y_prob, precision_target),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def bootstrap_pr_auc(y_true, y_prob, rounds: int = 300, seed: int = 42):
    """95% bootstrap CI for PR-AUC (the test set only has ~70-100 frauds, so results are noisy)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    n, vals = len(y_true), []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], y_prob[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------------------- model cost
def count_params_m(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def latency_ms_per_sample(model, input_dim: int, device="cpu", warmup: int = 30, n: int = 300) -> float:
    """Single-sample inference latency (batch size 1), averaged over n runs."""
    model.eval()
    x = torch.randn(1, input_dim, device=device)
    for _ in range(warmup):
        model(x)
    if device != "cpu":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device != "cpu":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0
