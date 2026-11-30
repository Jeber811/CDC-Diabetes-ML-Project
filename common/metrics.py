"""Shared evaluation so every model in the group reports the same numbers.

    from common.metrics import evaluate
    m = evaluate(y_true, proba, class_names=d["class_names"], fit_seconds=..., predict_seconds=...)

`proba` is an (n, K) array of class probabilities (for binary, K=2: [P(0), P(1)]).
Predictions are argmax(proba * class_scale); `class_scale` (default all 1) lets you shift the
decision rule (e.g. tuned on VALIDATION to maximize macro-F1) without retraining.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score)


def predict(proba: np.ndarray, class_scale: np.ndarray | None = None) -> np.ndarray:
    p = proba if class_scale is None else proba * np.asarray(class_scale)[None, :]
    return p.argmax(1)


def evaluate(y_true, proba, class_names=None, class_scale=None, fit_seconds=None, predict_seconds=None) -> dict:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=np.float64)
    K = proba.shape[1]
    names = class_names or [str(k) for k in range(K)]
    y_pred = predict(proba, class_scale)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(K)), zero_division=0)
    onehot = np.eye(K)[y_true]
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auroc": roc_auc_score(y_true, proba[:, 1]) if K == 2 else roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
        "pr_auc": average_precision_score(y_true, proba[:, 1]) if K == 2 else average_precision_score(onehot, proba, average="macro"),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(K))).tolist(),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }
    for k, n in enumerate(names):
        key = n.lower().replace(" ", "_")
        out[f"precision_{key}"], out[f"recall_{key}"], out[f"f1_{key}"] = prec[k], rec[k], f1[k]
    return out


def tune_class_scale(y_val, proba_val, grid=np.geomspace(0.25, 16, 25)) -> np.ndarray:
    """Coordinate search over per-class multipliers (class 0 fixed at 1) maximizing VALIDATION macro-F1."""
    K = proba_val.shape[1]
    scale = np.ones(K)
    for _ in range(2):
        for k in range(1, K):
            best = (-1, scale[k])
            for g in grid:
                s = scale.copy(); s[k] = g
                f = f1_score(y_val, predict(proba_val, s), average="macro", zero_division=0)
                if f > best[0]:
                    best = (f, g)
            scale[k] = best[1]
    return scale
