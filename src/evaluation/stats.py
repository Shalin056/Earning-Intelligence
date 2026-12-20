"""Statistical helpers: bootstrap confidence intervals and the DeLong AUC test."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def bootstrap_auc(y, p, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for ROC-AUC, plus a one-sided p-value for AUC <= 0.5."""
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        raise ValueError(
            "AUC needs both classes (some calls that beat the market and some that didn't).")
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    aucs = np.asarray(aucs)
    return {
        "auc": float(roc_auc_score(y, p)),
        "ci_low": float(np.quantile(aucs, alpha / 2)),
        "ci_high": float(np.quantile(aucs, 1 - alpha / 2)),
        "p_value_vs_random": float((np.sum(aucs <= 0.5) + 1) / (len(aucs) + 1)),
    }


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y, p1, p2) -> dict:
    """
    Paired DeLong test (DeLong et al., 1988; fast form of Sun & Xu, 2014)
    for H0: AUC(p1) == AUC(p2) on the same labels. Two-sided p-value.
    """
    y = np.asarray(y).astype(int)
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return {
        "auc_1": float(aucs[0]),
        "auc_2": float(aucs[1]),
        "delta": float(diff),
        "z": float(z),
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }
