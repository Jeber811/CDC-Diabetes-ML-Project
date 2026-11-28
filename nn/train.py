"""Train one model on one input representation; save probabilities + metrics; append to results.csv.

Examples (from repo root):
  python -m nn.train --input raw --model mlp --seed 0
  python -m nn.train --input random:3 --model cnn_small --seed 0 --label 3class
  python -m nn.train --input deepinsight:tsne:7 --model cnn_small --seed 1
  python -m nn.train --input igtd --model cnn_small --seed 0
  python -m nn.train --input nctd --model cnn_wang --seed 0
  python -m nn.train --input raw --model xgb --seed 0        # sanity reference
Add --subsample 0.1 for a fast smoke test.
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from common.data import load_split
from common.metrics import evaluate, tune_class_scale

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "nn" / "results" / "results.csv"


def build_inputs(spec, d):
    """Return (X_train, X_val, X_test, layout_or_None) for an input spec."""
    if spec == "raw":
        return d["X_train"], d["X_val"], d["X_test"], None
    if spec == "nctd":
        from nn.layouts import render_nctd
        return render_nctd(d["X_train"]), render_nctd(d["X_val"]), render_nctd(d["X_test"]), None
    from nn.layouts import make_layout
    lay = make_layout(spec, d["X_train"])
    return lay.render(d["X_train"]), lay.render(d["X_val"]), lay.render(d["X_test"]), lay


def class_weights(y, K, mode):
    if mode == "none":
        return np.ones(K)
    w = len(y) / (K * np.bincount(y, minlength=K))           # "balanced"
    return np.sqrt(w) if mode == "sqrt" else w


def train_torch(a, Xtr, ytr, Xva, yva, Xte, K, run_dir):
    import torch
    import torch.nn.functional as F
    from nn.models import build
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda x: torch.as_tensor(x, device=dev)
    Xtr_t, ytr_t, Xva_t, Xte_t = T(Xtr), T(ytr), T(Xva), T(Xte)
    model = build(a.model, Xtr.shape[1:], K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    wnp = class_weights(ytr, K, a.class_weight).astype(np.float32)
    w = T(wnp)
    g = torch.Generator(device=dev).manual_seed(a.seed)

    @torch.no_grad()
    def proba(X):
        model.eval()
        return torch.cat([F.softmax(model(X[i:i + 8192]), 1) for i in range(0, len(X), 8192)]).cpu().numpy()

    best, best_state, bad, hist, best_ep = -np.inf, None, 0, [], 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=dev, generator=g)
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            loss = F.cross_entropy(model(Xtr_t[b]), ytr_t[b], weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        pv = proba(Xva_t)
        mv = evaluate(yva, pv)
        wv = wnp[yva]                                       # class-weighted val CE = the training objective
        vloss = float((wv * -np.log(np.clip(pv[np.arange(len(yva)), yva], 1e-12, None))).sum() / wv.sum())
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1": mv["macro_f1"],
                     "val_auroc": mv["auroc"], "val_loss": vloss})
        if a.es_metric == "tuned_f1":                       # macro-F1 after the val-tuned decision rule
            score = evaluate(yva, pv, class_scale=tune_class_scale(yva, pv))["macro_f1"]
            hist[-1]["val_tuned_f1"] = score
        else:
            score = {"macro_f1": mv["macro_f1"], "auroc": mv["auroc"], "loss": -vloss}[a.es_metric]   # higher = better
        if score > best:
            best, bad, best_ep = score, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    fit_s = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, run_dir / "model.pt")
    t1 = time.time(); pva, pte = proba(Xva_t), proba(Xte_t); pred_s = time.time() - t1
    n_params = sum(p.numel() for p in model.parameters())
    return pva, pte, fit_s, pred_s, {"epochs_run": len(hist), "es_metric": a.es_metric, "best_es_score": best,
                                     "best_epoch": best_ep,
                                     "n_params": n_params, "history": hist}


def train_xgb(a, Xtr, ytr, Xva, yva, Xte, K):
    import xgboost as xgb
    sw = class_weights(ytr, K, a.class_weight)[ytr]
    m = xgb.XGBClassifier(n_estimators=a.xgb_trees, learning_rate=a.xgb_lr, max_depth=a.xgb_depth, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", device="cuda", early_stopping_rounds=50, random_state=a.seed,
                          eval_metric="mlogloss" if K > 2 else "logloss")
    t0 = time.time()
    m.fit(Xtr.reshape(len(Xtr), -1), ytr, sample_weight=sw, eval_set=[(Xva.reshape(len(Xva), -1), yva)], verbose=False)
    fit_s = time.time() - t0
    t1 = time.time(); pva, pte = m.predict_proba(Xva.reshape(len(Xva), -1)), m.predict_proba(Xte.reshape(len(Xte), -1))
    return pva, pte, fit_s, time.time() - t1, {"best_iteration": int(m.best_iteration), "n_estimators": a.xgb_trees,
                                               "xgb_lr": a.xgb_lr, "xgb_depth": a.xgb_depth}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="raw")
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn_small", "cnn_medeiros", "cnn_wang", "xgb"])
    ap.add_argument("--label", default="3class", choices=["binary", "3class", "binary_wang"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "sqrt", "none"])
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of TRAIN rows (smoke tests)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--es-metric", default="macro_f1", choices=["macro_f1", "loss", "auroc", "tuned_f1"],
                    help="early-stopping criterion on VALIDATION (loss = class-weighted CE)")
    ap.add_argument("--xgb-trees", type=int, default=2000)
    ap.add_argument("--xgb-lr", type=float, default=0.05)
    ap.add_argument("--xgb-depth", type=int, default=6)
    a = ap.parse_args()

    d = load_split(a.label)
    K = len(d["class_names"])
    Xtr, Xva, Xte, lay = build_inputs(a.input, d)
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    if a.subsample < 1:
        keep = np.random.default_rng(a.seed).choice(len(Xtr), int(a.subsample * len(Xtr)), replace=False)
        Xtr, ytr = Xtr[keep], ytr[keep]

    run_id = f"{a.label}__{a.input.replace(':', '-')}__{a.model}__s{a.seed}{('__' + a.tag) if a.tag else ''}"
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if lay is not None:
        (run_dir / "layout.json").write_text(lay.to_json())

    if a.model == "xgb":
        pva, pte, fit_s, pred_s, extra = train_xgb(a, Xtr, ytr, Xva, yva, Xte, K)
    else:
        pva, pte, fit_s, pred_s, extra = train_torch(a, Xtr, ytr, Xva, yva, Xte, K, run_dir)

    np.save(run_dir / "val_proba.npy", pva.astype(np.float32))
    np.save(run_dir / "test_proba.npy", pte.astype(np.float32))
    scale = tune_class_scale(yva, pva)                      # decision rule tuned on VALIDATION only
    m_val = evaluate(yva, pva, d["class_names"])
    m_test = evaluate(yte, pte, d["class_names"], fit_seconds=fit_s, predict_seconds=pred_s)
    m_test_tuned = evaluate(yte, pte, d["class_names"], class_scale=scale)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rec = {"run_id": run_id, "label": a.label, "input": a.input, "model": a.model, "seed": a.seed, "tag": a.tag,
           "subsample": a.subsample, "class_weight": a.class_weight, "lr": a.lr, "batch": a.batch,
           "input_shape": "x".join(map(str, Xtr.shape[1:])),
           "overlapped_features": lay.n_overlapped_features() if lay else "",
           "val_macro_f1": m_val["macro_f1"], "test_macro_f1_tuned": m_test_tuned["macro_f1"],
           "class_scale": json.dumps(np.round(scale, 3).tolist()),
           **{f"test_{k}": v for k, v in m_test.items() if k != "confusion"},
           "epochs_run": extra.get("epochs_run", extra.get("best_iteration")), "n_params": extra.get("n_params", ""),
           "git": commit, "host": socket.gethostname(), "time": time.strftime("%Y-%m-%d %H:%M")}
    (run_dir / "metrics.json").write_text(json.dumps({"record": rec, "val": m_val, "test": m_test,
                                                      "test_tuned": m_test_tuned, "extra": extra}, indent=1, default=float))
    results = RESULTS.with_name(f"results_{a.label}.csv")   # per label: columns differ (per-class metrics)
    results.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with open(results, "a", newline="") as fh:            # many array tasks append at once -> exclusive lock
        fcntl.flock(fh, fcntl.LOCK_EX)
        wr = csv.DictWriter(fh, fieldnames=list(rec.keys()), extrasaction="ignore")
        if fh.tell() == 0:
            wr.writeheader()
        wr.writerow(rec)
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
    print(json.dumps({k: rec[k] for k in ("run_id", "val_macro_f1", "test_macro_f1", "test_macro_f1_tuned",
                                          "test_auroc", "test_balanced_accuracy", "test_fit_seconds")}, default=float))


if __name__ == "__main__":
    main()
