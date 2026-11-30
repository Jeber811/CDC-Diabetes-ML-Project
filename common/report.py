"""Save one finished model the same way as every other model in the group (see PROTOCOL.md).

    from common.data import load_split
    from common.report import save_run
    d = load_split("3class")
    clf = RandomForestClassifier(class_weight="balanced", random_state=0).fit(d["X_train"], d["y_train"])
    save_run(d, model="rf", seed=0, proba_val=clf.predict_proba(d["X_val"]), proba_test=clf.predict_proba(d["X_test"]),
             fit_seconds=..., predict_seconds=..., params=clf.get_params())

Writes runs/<label>__<input>__<model>__s<seed>[__tag]/{val_proba.npy, test_proba.npy, metrics.json} and appends
one row to results/results_<label>.csv. Probabilities must be (n, K) with rows in load_split order
(= splits/val_idx.npy and splits/test_idx.npy order) and columns in class order (0..K-1).
"""
from __future__ import annotations

import csv
import fcntl
import json
import socket
import time
from pathlib import Path

import numpy as np

from common.metrics import evaluate, tune_class_scale

ROOT = Path(__file__).resolve().parents[1]


def save_run(d: dict, model: str, seed: int, proba_val, proba_test, fit_seconds=None, predict_seconds=None,
             params: dict | None = None, input: str = "raw", tag: str = "", class_weight: str = "") -> dict:
    label, names = d["label"], d["class_names"]
    K = len(names)
    pva, pte = np.asarray(proba_val, np.float64), np.asarray(proba_test, np.float64)
    assert pva.shape == (len(d["y_val"]), K) and pte.shape == (len(d["y_test"]), K), \
        f"need (n, {K}) probabilities in load_split row order; got {pva.shape} / {pte.shape}"
    assert np.allclose(pva.sum(1), 1, atol=1e-3) and np.allclose(pte.sum(1), 1, atol=1e-3), "rows must sum to 1"
    run_id = f"{label}__{input.replace(':', '-')}__{model}__s{seed}{('__' + tag) if tag else ''}"
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "val_proba.npy", pva.astype(np.float32))
    np.save(run_dir / "test_proba.npy", pte.astype(np.float32))
    scale = tune_class_scale(d["y_val"], pva)                 # decision rule tuned on VALIDATION only
    m_val = evaluate(d["y_val"], pva, names)
    m_test = evaluate(d["y_test"], pte, names, fit_seconds=fit_seconds, predict_seconds=predict_seconds)
    m_test_tuned = evaluate(d["y_test"], pte, names, class_scale=scale)
    rec = {"run_id": run_id, "label": label, "input": input, "model": model, "seed": seed, "tag": tag,
           "class_weight": class_weight, "val_macro_f1": m_val["macro_f1"], "test_macro_f1_tuned": m_test_tuned["macro_f1"],
           "class_scale": json.dumps(np.round(scale, 3).tolist()),
           **{f"test_{k}": v for k, v in m_test.items() if k != "confusion"},
           "host": socket.gethostname(), "time": time.strftime("%Y-%m-%d %H:%M")}
    (run_dir / "metrics.json").write_text(json.dumps({"record": rec, "split": d.get("split", "random"), "val": m_val, "test": m_test, "test_tuned": m_test_tuned,
                                                      "params": params or {}}, indent=1, default=str))
    results = ROOT / "results" / f"results_{label}.csv"
    results.parent.mkdir(exist_ok=True)
    with open(results, "a", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        wr = csv.DictWriter(fh, fieldnames=list(rec.keys()), extrasaction="ignore")
        if fh.tell() == 0:
            wr.writeheader()
        wr.writerow(rec)
        fcntl.flock(fh, fcntl.LOCK_UN)
    print(f"{run_id}: val macro-F1 {m_val['macro_f1']:.4f} | test macro-F1 {m_test['macro_f1']:.4f} "
          f"(val-tuned rule {m_test_tuned['macro_f1']:.4f}) | test AUROC {m_test['auroc']:.4f}")
    return rec
