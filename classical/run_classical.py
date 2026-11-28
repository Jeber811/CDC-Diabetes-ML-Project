"""Classical baselines the professor asked for (11/11 email): LR, k-NN (various k), Naive Bayes, SVM, CART, Random Forest.

    python -m classical.run_classical --label 3class --model knn [--n-jobs 8]

Protocol (PROTOCOL.md): group split via load_split, preprocessing fit on train only, hyperparameters chosen on
VALIDATION only (primary: val macro-F1 after the val-tuned decision rule, same as the NN protocol), test evaluated
once per final model. Every hyperparameter tried is logged to results/grid_<label>_<model>.csv (for the report),
and the chosen config is saved with common.report.save_run (probabilities for ensembles and significance tests).
Deterministic models get seed 0 only; stochastic ones (CART, RF, SVM) get seeds 0-2 for the chosen config.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np

from common.data import load_split
from common.metrics import evaluate, tune_class_scale
from common.report import save_run

ROOT = Path(__file__).resolve().parents[1]


def val_scores(yv, pv):
    return {"val_f1_argmax": evaluate(yv, pv)["macro_f1"],
            "val_f1_tuned": evaluate(yv, pv, class_scale=tune_class_scale(yv, pv))["macro_f1"],
            "val_auroc": evaluate(yv, pv)["auroc"]}


# ---------------------------------------------------------------- model factories: params -> fitted predict_proba fn
def make_lr(p, seed, d, nj):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=p["C"], class_weight="balanced", max_iter=3000)
    clf.fit(d["X_train"], d["y_train"])
    return clf.predict_proba, clf.get_params()


def make_nb(p, seed, d, nj):
    if p["kind"] == "gaussian":
        from sklearn.naive_bayes import GaussianNB
        clf = GaussianNB(var_smoothing=p["var_smoothing"]).fit(d["X_train_raw"], d["y_train"])
        return (lambda X: clf.predict_proba(X)), clf.get_params()
    # Categorical NB on the integer codes (every feature is binary, ordinal or a small integer count).
    from sklearn.naive_bayes import CategoricalNB
    hi = d["X_train_raw"].max(0).astype(int)
    enc = lambda X: np.clip(X, 0, hi).astype(int)          # unseen larger codes -> train max (fit on train only)
    clf = CategoricalNB(alpha=p["alpha"], min_categories=hi + 1).fit(enc(d["X_train_raw"]), d["y_train"])
    return (lambda X: clf.predict_proba(enc(X))), clf.get_params()


def make_cart(p, seed, d, nj):
    from sklearn.tree import DecisionTreeClassifier
    clf = DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                 class_weight="balanced", random_state=seed).fit(d["X_train_raw"], d["y_train"])
    return clf.predict_proba, clf.get_params()


def make_rf(p, seed, d, nj):
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                 max_features="sqrt", class_weight="balanced_subsample", n_jobs=nj,
                                 random_state=seed).fit(d["X_train_raw"], d["y_train"])
    return clf.predict_proba, {k: v for k, v in clf.get_params().items() if k != "n_jobs"}


def make_svm(p, seed, d, nj):
    """Linear SVM, or an RBF SVM via a Nystroem kernel approximation (an exact kernel SVM is O(n^2) on 177k rows).
    LinearSVC has no predict_proba, so it is wrapped in CalibratedClassifierCV (sigmoid, 3-fold on TRAIN), per PROTOCOL."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.kernel_approximation import Nystroem
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    svc = LinearSVC(C=p["C"], class_weight="balanced", dual=False, max_iter=5000)
    base = svc if p["kernel"] == "linear" else make_pipeline(
        Nystroem(kernel="rbf", gamma=p["gamma"], n_components=1000, random_state=seed), svc)
    clf = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(d["X_train"], d["y_train"])
    return clf.predict_proba, {"C": p["C"], "kernel": p["kernel"], "gamma": p.get("gamma"), "calibration": "sigmoid cv=3",
                               "class_weight": "balanced", "nystroem_components": 1000 if p["kernel"] != "linear" else None}


GRIDS = {
    "lr": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "nb": [{"kind": "gaussian", "var_smoothing": v} for v in (1e-9, 1e-6, 1e-3)]
          + [{"kind": "categorical", "alpha": a} for a in (0.1, 1.0, 10.0)],
    "cart": [{"max_depth": md, "min_samples_leaf": ml} for md, ml in itertools.product((4, 6, 8, 10, 12, None), (1, 20, 100))],
    "rf": [{"max_depth": md, "min_samples_leaf": ml} for md, ml in itertools.product((None, 12, 20), (1, 5, 20))],
    "svm": [{"kernel": "linear", "C": c} for c in (0.01, 0.1, 1.0)]
           + [{"kernel": "rbf_nystroem", "C": c, "gamma": g} for c, g in itertools.product((0.1, 1.0), (0.05, 0.2))],
}
FACTORIES = {"lr": make_lr, "nb": make_nb, "cart": make_cart, "rf": make_rf, "svm": make_svm}
STOCHASTIC = {"cart", "rf", "svm"}


# ---------------------------------------------------------------- k-NN: one neighbour search, every k from it
def run_knn(d, label, nj, grid_rows):
    """StandardScaler fit on train (as in Liam's notebook); uniform and distance-weighted votes; k chosen on val."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    ks = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101)
    K = len(d["class_names"])
    sc = StandardScaler().fit(d["X_train_raw"])
    Xtr, ytr = sc.transform(d["X_train_raw"]), d["y_train"]
    t = time.time(); nn = NearestNeighbors(n_neighbors=max(ks), n_jobs=nj).fit(Xtr); fit_s = time.time() - t

    def votes(dist, ind, k, weights):
        w = np.ones((len(ind), k)) if weights == "uniform" else 1.0 / (dist[:, :k] + 1e-6)
        P = np.zeros((len(ind), K))
        for c in range(K):
            P[:, c] = (w * (ytr[ind[:, :k]] == c)).sum(1)
        return P / P.sum(1, keepdims=True)

    t = time.time(); dv, iv = nn.kneighbors(sc.transform(d["X_val_raw"])); val_s = time.time() - t
    best = None
    for k, wt in itertools.product(ks, ("uniform", "distance")):
        s = val_scores(d["y_val"], votes(dv, iv, k, wt))
        grid_rows.append({"label": label, "model": "knn", "seed": 0, "params": f"k={k} weights={wt}", **s,
                          "fit_seconds": round(fit_s, 2)})
        if best is None or s["val_f1_tuned"] > best[0]:
            best = (s["val_f1_tuned"], k, wt)
    _, k, wt = best
    pv = votes(dv, iv, k, wt)
    t = time.time(); dt, it = nn.kneighbors(sc.transform(d["X_test_raw"]), n_neighbors=k); pt = votes(dt, it, k, wt)
    pred_s = time.time() - t
    save_run(d, model="knn", seed=0, proba_val=pv, proba_test=pt, fit_seconds=fit_s, predict_seconds=pred_s,
             params={"k": k, "weights": wt, "scaler": "StandardScaler(train)", "k_grid": list(ks)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="3class", choices=["3class", "binary", "binary_wang"])
    ap.add_argument("--model", required=True, choices=["lr", "nb", "cart", "rf", "svm", "knn"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    d = load_split(a.label)
    grid_rows = []
    if a.model == "knn":
        run_knn(d, a.label, a.n_jobs, grid_rows)
    else:
        make = FACTORIES[a.model]
        best = None
        for p in GRIDS[a.model]:                                       # selection on seed 0, validation only
            t = time.time(); proba, _ = make(p, 0, d, a.n_jobs); fs = time.time() - t
            s = val_scores(d["y_val"], proba(d["X_val_raw"] if a.model in ("nb", "cart", "rf") else d["X_val"]))
            grid_rows.append({"label": a.label, "model": a.model, "seed": 0,
                              "params": " ".join(f"{k}={v}" for k, v in p.items()), **s, "fit_seconds": round(fs, 2)})
            print(grid_rows[-1], flush=True)
            if best is None or s["val_f1_tuned"] > best[0]:
                best = (s["val_f1_tuned"], p)
        p = best[1]
        raw = a.model in ("nb", "cart", "rf")
        for seed in (range(a.seeds) if a.model in STOCHASTIC else [0]):
            t = time.time(); proba, params = make(p, seed, d, a.n_jobs); fs = time.time() - t
            t = time.time()
            pv = proba(d["X_val_raw"] if raw else d["X_val"]); pt = proba(d["X_test_raw"] if raw else d["X_test"])
            ps = time.time() - t
            save_run(d, model=a.model, seed=seed, proba_val=pv, proba_test=pt, fit_seconds=fs, predict_seconds=ps,
                     params={**params, "selected_from_grid": GRIDS[a.model]}, input="raw",
                     class_weight="" if a.model == "nb" else "balanced")
    out = ROOT / "results" / f"grid_{a.label}_{a.model}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
