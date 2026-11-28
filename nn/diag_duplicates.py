"""Diagnostic: do exact duplicate rows between train and val/test inflate the metrics?

Uses the saved probabilities of every full-data run (no retraining). Writes nn/results/diag_duplicates.csv.
    python -m nn.diag_duplicates
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np

from common.data import load_split
from common.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
out_rows = []
for label in ("3class", "binary", "binary_wang"):
    d = load_split(label, scale=None)
    tr = {r.tobytes() for r in d["X_train_raw"].astype(np.int16)}
    seen = {s: np.array([r.tobytes() in tr for r in d[f"X_{s}_raw"].astype(np.int16)]) for s in ("val", "test")}
    print(f"{label}: val rows with an exact train duplicate {seen['val'].mean():.3%}, test {seen['test'].mean():.3%}")
    for p in sorted(glob.glob(str(ROOT / "runs" / f"{label}__*" / "metrics.json"))):
        rec = json.load(open(p))["record"]
        if float(rec.get("subsample", 1)) < 1:
            continue
        pte = np.load(Path(p).parent / "test_proba.npy")
        y = d["y_test"]
        row = {"run_id": rec["run_id"], "label": label, "test_dup_frac": seen["test"].mean()}
        for name, m in (("all", np.ones(len(y), bool)), ("dup", seen["test"]), ("novel", ~seen["test"])):
            e = evaluate(y[m], pte[m], d["class_names"])
            row[f"{name}_macro_f1"], row[f"{name}_auroc"] = e["macro_f1"], e["auroc"]
        out_rows.append(row)
dst = ROOT / "nn" / "results" / "diag_duplicates.csv"
with open(dst, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
gap = np.array([r["all_macro_f1"] - r["novel_macro_f1"] for r in out_rows])
print(f"wrote {dst} ({len(out_rows)} runs); macro-F1 all minus novel-only: mean {gap.mean():+.4f}, max {gap.max():+.4f}")
