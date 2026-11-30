"""Shared loader for finished runs (NN, XGB, classical, ensembles): every run folder has metrics.json + val/test probas.

A "config" is one (input, model, tag) combination; its seeds are grouped. Smoke/check/diag runs and subsampled runs are
excluded. Random layouts keep their own config (random:<r>) so they can be shown as a distribution.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKIP_TAG_PREFIXES = ("smoke", "check", "diag")


def family(inp: str, model: str) -> str:
    if model.startswith("ensemble"):
        return "ensemble"
    if model in ("lr", "nb", "cart", "rf", "svm", "knn", "mog", "ordlr"):
        return "classical"
    if model == "xgb":
        return "boosting"
    if model == "mlp":
        return "nn_tabular"
    return "cnn_image"


def load_runs(label: str, include_tags: bool = True) -> dict:
    """{(input, model, tag): [run dicts sorted by seed]}; run dict has record/val/test/test_tuned/pva/pte/dir."""
    cfg = defaultdict(list)
    for p in sorted((ROOT / "runs").glob(f"{label}__*/metrics.json")):
        m = json.loads(p.read_text())
        r = m["record"]
        tag = r.get("tag") or ""
        if tag.startswith(SKIP_TAG_PREFIXES) or float(r.get("subsample", 1) or 1) < 1:
            continue
        if tag and not include_tags:
            continue
        d = p.parent
        if not (d / "val_proba.npy").exists() or not (d / "test_proba.npy").exists():
            continue
        cfg[(r["input"], r["model"], tag)].append({**m, "dir": d, "seed": int(r["seed"]),
                                                    "pva": np.load(d / "val_proba.npy").astype(np.float64),
                                                    "pte": np.load(d / "test_proba.npy").astype(np.float64)})
    for k in cfg:
        cfg[k].sort(key=lambda x: x["seed"])
    return dict(cfg)


def config_name(key) -> str:
    inp, model, tag = key
    return f"{model}[{inp}]" + (f"({tag})" if tag else "")


def fast_macro_f1(y, pred, K):
    """Macro-F1 from confusion counts (numpy only; used inside bootstraps)."""
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K).astype(np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return f1.mean()
