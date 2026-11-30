"""Compare the diagnostic variants (make_diag.py) with the main-sweep baseline, on VALIDATION metrics.

    python -m nn.diag_report            # prints a table, writes nn/results/diag_report.csv

Baseline = main sweep runs (tag "", es=macro_f1, patience 5, 30 epochs; XGB 2000 trees, lr 0.05), seeds 0-2.
Selection columns are validation-only. Test columns are shown for information and must not drive the choice.
"""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.data import load_split
from common.metrics import evaluate, tune_class_scale

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {("raw", "mlp"), ("hand", "cnn_small"), ("deepinsight:tsne:7", "cnn_small"), ("raw", "xgb")}
rows = []
for label in ("3class", "binary"):
    d = load_split(label)
    yv = d["y_val"]
    for p in glob.glob(str(ROOT / "runs" / f"{label}__*" / "metrics.json")):
        m = json.load(open(p))
        r, e = m["record"], m.get("extra", {})
        if float(r.get("subsample", 1)) < 1 or (r["input"], r["model"]) not in CONFIGS or int(r["seed"]) > 2:
            continue
        if not (r["tag"] == "" or r["tag"].startswith("diag_")):
            continue
        pv = np.load(Path(p).parent / "val_proba.npy")
        rows.append({
            "label": label, "input": r["input"], "model": r["model"], "variant": r["tag"] or "baseline", "seed": int(r["seed"]),
            "val_f1_argmax": m["val"]["macro_f1"],
            "val_f1_tuned": evaluate(yv, pv, class_scale=tune_class_scale(yv, pv))["macro_f1"],
            "val_auroc": m["val"]["auroc"],
            "val_recall_prediabetes": m["val"].get("recall_prediabetes", ""),
            "best_epoch_or_iter": e.get("best_epoch", e.get("best_iteration",
                                   int(np.argmax([h["val_macro_f1"] for h in e["history"]])) if "history" in e else "")),
            "epochs_run_or_tree_cap": e.get("n_estimators", 2000) if r["model"] == "xgb" else len(e.get("history", [])),
            "test_f1_argmax": r["test_macro_f1"], "test_f1_tuned": r["test_macro_f1_tuned"], "test_auroc": r["test_auroc"],
        })

dst = ROOT / "nn" / "results" / "diag_report.csv"
with open(dst, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

g = defaultdict(list)
for r in rows:
    g[(r["label"], r["input"], r["model"], r["variant"])].append(r)
cols = ["val_f1_argmax", "val_f1_tuned", "val_auroc", "test_f1_argmax", "test_f1_tuned", "test_auroc"]
print(f"{'label':7s} {'input':19s} {'model':10s} {'variant':22s} n  " + "  ".join(f"{c:>15s}" for c in cols) + "  best_ep/iter")
for k in sorted(g):
    v = g[k]
    stats = []
    for c in cols:
        x = np.array([float(r[c]) for r in v])
        stats.append(f"{x.mean():.4f}±{x.std(ddof=1) if len(x) > 1 else 0:.4f}")
    be = [r["best_epoch_or_iter"] for r in v]
    print(f"{k[0]:7s} {k[1]:19s} {k[2]:10s} {k[3]:22s} {len(v)}  " + "  ".join(f"{s:>15s}" for s in stats) + f"  {be}")
print(f"\nwrote {dst}")
