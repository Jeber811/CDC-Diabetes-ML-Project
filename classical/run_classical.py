"""Classical baselines the professor asked for (11/11 email): LR, k-NN (various k), Naive Bayes, SVM, CART, Random Forest.

    python -m classical.run_classical --label 3class --model knn [--n-jobs 8]

Protocol (PROTOCOL.md): group split via load_split, preprocessing fit on train only, hyperparameters chosen on
VALIDATION only (primary: val macro-F1 after the val-tuned decision rule, same as the NN protocol), test evaluated
once per final model. Every hyperparameter tried is logged to results/grid_<label>_<model>.csv (for the report),
and the chosen config is saved with common.report.save_run (probabilities for ensembles and significance tests).
Deterministic models get seed 0 only; stochastic ones (CART, RF, SVM, MoG) get seeds 0-2 for the chosen config.

11/29 additions (teammates' notebooks brought under the shared protocol; input "std7" = the notebooks' preprocessing,
StandardScaler fit on train for BMI, MentHlth, PhysHlth, GenHlth, Age, Education, Income; binary columns kept 0/1):
  --model mog                Liam's Mixture of Gaussians (CDC_Diabetes_Mixture_of_Gaussians.ipynb, commit 9a4f9f4):
                             one diagonal-Gaussian mixture per class, Adamax lr 1e-2, batch 1024, <=50 epochs, early
                             stopping on per-class val feature NLL (patience 20), variance floor 0.01, learned mixing
                             weights, Bayes rule with train class priors; K per class in (1, 3, 10, 25).
  --model ordlr              CDC_Diabetes_Ordinal_Logistic_Regression.ipynb: proportional-odds model, L-BFGS, L2 in
                             (0, 1e-3, 1e-2) x (unweighted, balanced) (3-class only; for binary it is plain LR).
  --model svm --input std7   Michel's CDC_Diabetes_svm_test.ipynb: LinearSVC(balanced, dual=False), C in
                             (0.001, 0.01, 0.1, 1) x prediabetes weight multiplier (1, 2, 3, 5); probabilities from
                             CalibratedClassifierCV (sigmoid, cv=3 on train), as in his final cell.
  --model knn --input std7   Liam's CDC_Diabetes_KNN.ipynb: Euclidean, uniform vote, k in (1,3,5,7,9,11,15,31).
  --select argmax            choose on val macro-F1 of the plain argmax (the notebooks' rule) instead of the
                             protocol's val-tuned rule; used with --tag check_nb* to reproduce the notebooks' numbers.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np

from common.data import load_split, notebook_features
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


def make_svm_nb(p, seed, d, nj):
    """Michel's notebook SVM on the std7 features (see module docstring)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC
    from sklearn.utils.class_weight import compute_class_weight
    y = d["y_train"]
    K = len(d["class_names"])
    w = compute_class_weight("balanced", classes=np.arange(K), y=y)
    cw = {k: float(w[k]) for k in range(K)}
    if K == 3:
        cw[1] *= p["prediabetes_mult"]
    svc = LinearSVC(C=p["C"], class_weight=cw, dual=False, max_iter=5000, tol=0.001, random_state=seed)
    clf = CalibratedClassifierCV(svc, method="sigmoid", cv=3).fit(d["X_train_std7"], y)
    return clf.predict_proba, {"C": p["C"], "class_weight": cw, "prediabetes_mult": p.get("prediabetes_mult", 1),
                               "calibration": "sigmoid cv=3", "features": "std7"}


def make_mog(p, seed, d, nj):
    """Liam's class-conditional Mixture of Gaussians, ported from his notebook (module docstring)."""
    import math
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
    torch.set_num_threads(max(1, nj))
    EPS = 1e-7

    class MoG(tnn.Module):
        def __init__(self, D, K):
            super().__init__()
            self.mu = tnn.Parameter(torch.randn(1, K, D) * 0.5)
            self.log_var = tnn.Parameter(torch.zeros(1, K, D))
            self.w = tnn.Parameter(torch.zeros(1, K))

        def log_prob(self, x):
            log_pi = torch.log(F.softmax(self.w, 1) + EPS)
            log_N = ((-0.5 * math.log(2 * math.pi)) - 0.5 * self.log_var
                     - 0.5 * torch.exp(-self.log_var) * (x.unsqueeze(1) - self.mu) ** 2).sum(2)
            return torch.logsumexp(log_pi + log_N, 1)

    Xtr = torch.from_numpy(d["X_train_std7"].astype(np.float32))
    Xva = torch.from_numpy(d["X_val_std7"].astype(np.float32))
    ytr, yva = d["y_train"], d["y_val"]
    classes = np.arange(len(d["class_names"]))
    log_prior = torch.from_numpy(np.log(np.bincount(ytr, minlength=len(classes)) / len(ytr)).astype(np.float32))
    bs, min_lv, models, epochs_run = 1024, math.log(0.01), [], []
    for c in classes:
        torch.manual_seed(seed + int(c))
        gen = torch.Generator().manual_seed(seed + int(c))
        tr, va = Xtr[ytr == c], Xva[yva == c]
        m = MoG(Xtr.shape[1], p["K"])
        opt = torch.optim.Adamax(m.parameters(), lr=1e-2)
        best, best_state, bad, n_ep = float("inf"), None, 0, 0
        for ep in range(50):
            m.train()
            for i in torch.randperm(len(tr), generator=gen).split(bs):
                loss = -m.log_prob(tr[i]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    m.log_var.clamp_(min=min_lv)
            n_ep += 1
            with torch.no_grad():
                m.eval()
                nll = -sum(m.log_prob(b).sum().item() for b in va.split(bs)) / len(va)
            if not math.isfinite(nll):
                raise FloatingPointError("validation feature NLL is non-finite")
            if nll < best:
                best, bad = nll, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
            if bad > 20:
                break
        m.load_state_dict(best_state)
        models.append(m); epochs_run.append(n_ep)

    @torch.no_grad()
    def proba(X):
        X = torch.from_numpy(np.asarray(X, np.float32))
        out = []
        for b in X.split(8192):
            ld = torch.stack([m.log_prob(b) for m in models], 1) + log_prior
            out.append(torch.softmax(ld.double(), 1).numpy())
        return np.concatenate(out)
    return proba, {"K_per_class": p["K"], "optimizer": "Adamax lr=1e-2", "batch": bs, "max_epochs": 50, "patience": 20,
                   "var_floor": 0.01, "epochs_run": epochs_run, "features": "std7", "priors": "train class frequencies"}


def make_ordlr(p, seed, d, nj):
    """Proportional-odds ordinal LR, ported from CDC_Diabetes_Ordinal_Logistic_Regression.ipynb (3-class only)."""
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
    torch.set_num_threads(max(1, nj))
    X = torch.from_numpy(d["X_train_std7"].astype(np.float64))
    y = torch.from_numpy(d["y_train"].astype(np.int64))
    counts = torch.bincount(y, minlength=3).to(torch.float64)
    cw = torch.ones_like(counts) if p["weights"] == "unweighted" else len(y) / (3 * counts)

    class Ord(tnn.Module):
        def __init__(self, n, rates):
            super().__init__()
            cuts = torch.logit(rates)
            self.beta = tnn.Parameter(torch.zeros(n, dtype=torch.float64))
            self.first_cut = tnn.Parameter(cuts[0].clone())
            self.raw_gap = tnn.Parameter(torch.log(torch.expm1(cuts[1] - cuts[0])))

        def logp(self, Z):
            gap = F.softplus(self.raw_gap) + 1e-6
            lower = self.first_cut - Z @ self.beta
            upper = lower + gap
            return torch.stack((F.logsigmoid(lower),
                                F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-gap)),
                                F.logsigmoid(-upper)), 1)

    eff = counts * cw
    m = Ord(X.shape[1], eff.cumsum(0)[:-1] / eff.sum())
    opt = torch.optim.LBFGS(m.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    rw = cw[y]

    def closure():
        opt.zero_grad()
        lp = m.logp(X).gather(1, y[:, None]).squeeze(1)
        loss = -(rw * lp).mean() + 0.5 * p["l2"] * m.beta.square().sum()
        loss.backward()
        return loss
    opt.step(closure)

    @torch.no_grad()
    def proba(Z):
        P = m.logp(torch.from_numpy(np.asarray(Z, np.float64))).exp().numpy()
        return P / P.sum(1, keepdims=True)
    return proba, {"l2": p["l2"], "weights": p["weights"], "features": "std7", "optimizer": "LBFGS max_iter=100 strong_wolfe",
                   "beta": m.beta.detach().numpy().round(4).tolist()}


GRIDS = {
    "lr": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "nb": [{"kind": "gaussian", "var_smoothing": v} for v in (1e-9, 1e-6, 1e-3)]
          + [{"kind": "categorical", "alpha": a} for a in (0.1, 1.0, 10.0)],
    "cart": [{"max_depth": md, "min_samples_leaf": ml} for md, ml in itertools.product((4, 6, 8, 10, 12, None), (1, 20, 100))],
    "rf": [{"max_depth": md, "min_samples_leaf": ml} for md, ml in itertools.product((None, 12, 20), (1, 5, 20))],
    "svm": [{"kernel": "linear", "C": c} for c in (0.01, 0.1, 1.0)]
           + [{"kernel": "rbf_nystroem", "C": c, "gamma": g} for c, g in itertools.product((0.1, 1.0), (0.05, 0.2))],
}
GRIDS_STD7 = {
    "svm": [{"C": c, "prediabetes_mult": m} for c, m in itertools.product((0.001, 0.01, 0.1, 1.0), (1, 2, 3, 5))],
    "mog": [{"K": k} for k in (1, 3, 10, 25)],
    "ordlr": [{"l2": l2, "weights": w} for w, l2 in itertools.product(("unweighted", "balanced"), (0.0, 0.001, 0.01))],
}
FACTORIES = {"lr": make_lr, "nb": make_nb, "cart": make_cart, "rf": make_rf, "svm": make_svm}
FACTORIES_STD7 = {"svm": make_svm_nb, "mog": make_mog, "ordlr": make_ordlr}
STOCHASTIC = {"cart", "rf", "svm", "mog"}
STD7_ONLY = {"mog", "ordlr"}


# ---------------------------------------------------------------- k-NN: one neighbour search, every k from it
def run_knn(d, label, nj, grid_rows, inp="raw", select="val_f1_tuned", tag="", seed=0):
    """Default: StandardScaler on all 21 features, uniform and distance votes, k in 1..101.
    inp="std7": exactly Liam's notebook (7 columns standardized, uniform vote, k in 1..31). k chosen on val."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    K = len(d["class_names"])
    if inp == "std7":
        ks, wts = (1, 3, 5, 7, 9, 11, 15, 31), ("uniform",)
        Xtr, Xva_, Xte_ = d["X_train_std7"], d["X_val_std7"], d["X_test_std7"]
        scaler_desc = "StandardScaler(train) on 7 non-binary columns (notebook)"
    else:
        ks, wts = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101), ("uniform", "distance")
        sc = StandardScaler().fit(d["X_train_raw"])
        Xtr, Xva_, Xte_ = sc.transform(d["X_train_raw"]), sc.transform(d["X_val_raw"]), sc.transform(d["X_test_raw"])
        scaler_desc = "StandardScaler(train)"
    ytr = d["y_train"]
    t = time.time(); nn = NearestNeighbors(n_neighbors=max(ks), n_jobs=nj).fit(Xtr); fit_s = time.time() - t

    def votes(dist, ind, k, weights):
        w = np.ones((len(ind), k)) if weights == "uniform" else 1.0 / (dist[:, :k] + 1e-6)
        P = np.zeros((len(ind), K))
        for c in range(K):
            P[:, c] = (w * (ytr[ind[:, :k]] == c)).sum(1)
        return P / P.sum(1, keepdims=True)

    t = time.time(); dv, iv = nn.kneighbors(Xva_); val_s = time.time() - t
    best = None
    for k, wt in itertools.product(ks, wts):
        s = val_scores(d["y_val"], votes(dv, iv, k, wt))
        grid_rows.append({"label": label, "model": "knn", "input": inp, "seed": 0, "params": f"k={k} weights={wt}", **s,
                          "fit_seconds": round(fit_s, 2)})
        if best is None or s[select] > best[0]:
            best = (s[select], k, wt)
    _, k, wt = best
    pv = votes(dv, iv, k, wt)
    t = time.time(); dt, it = nn.kneighbors(Xte_, n_neighbors=k); pt = votes(dt, it, k, wt)
    pred_s = time.time() - t
    save_run(d, model="knn", seed=seed, proba_val=pv, proba_test=pt, fit_seconds=fit_s, predict_seconds=pred_s, input=inp,
             tag=tag, params={"k": k, "weights": wt, "scaler": scaler_desc, "k_grid": list(ks), "selected_by": select})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="3class", choices=["3class", "binary", "binary_wang"])
    ap.add_argument("--model", required=True, choices=["lr", "nb", "cart", "rf", "svm", "knn", "mog", "ordlr"])
    ap.add_argument("--input", default="raw", choices=["raw", "std7"], help="std7 = teammates' notebook preprocessing")
    ap.add_argument("--select", default="tuned", choices=["tuned", "argmax"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of TRAIN rows (smoke tests only; use a smoke* tag)")
    a = ap.parse_args()
    if a.model in STD7_ONLY:
        a.input = "std7"
    if a.model == "ordlr" and a.label != "3class":
        raise SystemExit("ordlr is 3-class only (binary ordinal LR = plain LR)")
    select = "val_f1_tuned" if a.select == "tuned" else "val_f1_argmax"
    d = load_split(a.label)
    if a.subsample < 1:
        keep = np.random.default_rng(0).choice(len(d["y_train"]), int(a.subsample * len(d["y_train"])), replace=False)
        for k_ in ("X_train", "X_train_raw", "y_train"):
            d[k_] = d[k_][keep]
    for s_, X in notebook_features(d).items():
        d[f"X_{s_}_std7"] = X
    print(f"split={d['split']} label={a.label} model={a.model} input={a.input} select={select} tag={a.tag!r}", flush=True)
    grid_rows = []
    if a.model == "knn":
        run_knn(d, a.label, a.n_jobs, grid_rows, inp=a.input, select=select, tag=a.tag, seed=a.seed_base)
    else:
        std7 = a.input == "std7"
        make = (FACTORIES_STD7 if std7 else FACTORIES)[a.model]
        grid = (GRIDS_STD7 if std7 else GRIDS)[a.model]
        if std7 and a.model == "svm" and a.label != "3class":
            grid = [p for p in grid if p["prediabetes_mult"] == 1]
        xkey = "std7" if std7 else ("raw" if a.model in ("nb", "cart", "rf") else "")
        Xs = lambda s_: d[f"X_{s_}_{xkey}"] if xkey else d[f"X_{s_}"]
        best = None
        for p in grid:                                                 # selection on the first seed, validation only
            t = time.time(); proba, _ = make(p, a.seed_base, d, a.n_jobs); fs = time.time() - t
            s = val_scores(d["y_val"], proba(Xs("val")))
            grid_rows.append({"label": a.label, "model": a.model, "input": a.input, "seed": a.seed_base,
                              "params": " ".join(f"{k}={v}" for k, v in p.items()), **s, "fit_seconds": round(fs, 2)})
            print(grid_rows[-1], flush=True)
            if best is None or s[select] > best[0]:
                best = (s[select], p)
        p = best[1]
        stochastic = a.model in STOCHASTIC and not (std7 and a.model == "svm")   # LinearSVC(dual=False) is deterministic
        seeds = range(a.seed_base, a.seed_base + a.seeds) if stochastic else [a.seed_base]
        for seed in seeds:
            t = time.time(); proba, params = make(p, seed, d, a.n_jobs); fs = time.time() - t
            t = time.time()
            pv = proba(Xs("val")); pt = proba(Xs("test"))
            ps = time.time() - t
            save_run(d, model=a.model, seed=seed, proba_val=pv, proba_test=pt, fit_seconds=fs, predict_seconds=ps,
                     params={**params, "selected_from_grid": grid, "selected_by": select}, input=a.input, tag=a.tag,
                     class_weight="" if a.model in ("nb", "mog") else str(params.get("class_weight", params.get("weights", "balanced"))))
    suffix = ("_" + a.input if a.input != "raw" else "") + ("_" + a.tag if a.tag else "")
    out = ROOT / "results" / f"grid_{a.label}_{a.model}{suffix}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
