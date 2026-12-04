"""Discrimination, calibration and effect-size metrics."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def recall_at_fpr(y, p, fpr: float = 0.05) -> float:
    """Recall of distressed firms when 5 % of healthy firms are flagged."""
    y, p = np.asarray(y), np.asarray(p)
    thr = np.quantile(p[y == 0], 1 - fpr)
    return float((p[y == 1] > thr).mean()) if (y == 1).any() else np.nan


def evaluate(y, p) -> dict:
    y = np.asarray(y)
    if y.min() == y.max():
        return dict(auc=np.nan, prauc=np.nan, brier=np.nan, ece=np.nan, rec5=np.nan)
    return dict(
        auc=roc_auc_score(y, p),
        prauc=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        ece=ece(y, p),
        rec5=recall_at_fpr(y, p),
    )


def cliffs_delta(a, b) -> float:
    """Cliff's delta for paired-free comparison (a > b positive)."""
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def a12(a, b) -> float:
    """Vargha-Delaney A12: probability that a random a exceeds a random b."""
    return (cliffs_delta(a, b) + 1) / 2


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def wilcoxon(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
