"""Ensembles built from saved VALIDATION probabilities only (PROTOCOL.md section 8).

    python -m analysis.ensembles --label 3class

Members = one per config (seed-averaged probabilities), main configs only (tag ""; individual random layouts excluded).
Two member pools answer the research question "does adding the image CNNs help?":
  classical = classical baselines + XGBoost + MLP      all = classical pool + every CNN config
For each pool:
  ensemble_greedy_<pool>: Caruana forward selection with replacement (15 steps) on val macro-F1 (val-tuned rule)
  ensemble_stack_<pool>:  multinomial LR on log-probabilities of the pool's top-8 members (by val), C chosen by 5-fold CV
                          inside val; its val probabilities are out-of-fold (honest), test uses the model fit on all of val.
Saved with common.report.save_run (input "mixed"), so they appear in the summary and significance tables.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from analysis.runs_io import config_name, family, load_runs
from common.data import load_split
from common.metrics import evaluate, tune_class_scale
from common.report import save_run


def tuned_f1(y, p):
    return evaluate(y, p, class_scale=tune_class_scale(y, p))["macro_f1"]


def greedy(members, yv, steps=15):
    names = list(members)
    chosen, cur = [], None
    for _ in range(steps):
        best = None
        for n in names:
            p = members[n]["pva"] if cur is None else (cur * len(chosen) + members[n]["pva"]) / (len(chosen) + 1)
            f = tuned_f1(yv, p)
            if best is None or f > best[0]:
                best = (f, n, p)
        if chosen and best[0] <= tuned_f1(yv, cur) + 1e-5:
            break
        chosen.append(best[1]); cur = best[2]
    w = {n: chosen.count(n) / len(chosen) for n in set(chosen)}
    pva = sum(w[n] * members[n]["pva"] for n in w)
    pte = sum(w[n] * members[n]["pte"] for n in w)
    return pva, pte, w


def stack(members, yv, top=8, seed=0):
    order = sorted(members, key=lambda n: -members[n]["val_tuned"])[:top]
    Fv = np.hstack([np.log(np.clip(members[n]["pva"], 1e-6, 1)) for n in order])
    Ft = np.hstack([np.log(np.clip(members[n]["pte"], 1e-6, 1)) for n in order])
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        oof = np.zeros((len(yv), len(np.unique(yv))))
        for tr, te in skf.split(Fv, yv):
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Fv[tr], yv[tr])
            oof[te] = m.predict_proba(Fv[te])
        f = tuned_f1(yv, oof)
        if best is None or f > best[0]:
            best = (f, C, oof)
    _, C, oof = best
    meta = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Fv, yv)
    return oof, meta.predict_proba(Ft), {"members": order, "C": C, "meta": "LogisticRegression(balanced) on log-probas"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="3class")
    a = ap.parse_args()
    d = load_split(a.label)
    yv = d["y_val"]
    members = {}
    for key, runs in load_runs(a.label, include_tags=False).items():
        inp, model, _ = key
        if model.startswith("ensemble") or inp.startswith("random:"):
            continue
        pva = np.mean([r["pva"] for r in runs], 0); pte = np.mean([r["pte"] for r in runs], 0)
        members[config_name(key)] = {"pva": pva, "pte": pte, "family": family(inp, model), "val_tuned": tuned_f1(yv, pva)}
    print(f"{len(members)} candidate members:", sorted(members))
    pools = {"classical": {n: m for n, m in members.items() if m["family"] in ("classical", "boosting", "nn_tabular")},
             "cnn": {n: m for n, m in members.items() if m["family"] == "cnn_image"},   # Wang 2026-style: CNNs over image types
             "all": members}
    for pool, mem in pools.items():
        if len(mem) < 2:
            print(f"skip pool {pool}: {len(mem)} members"); continue
        pva, pte, w = greedy(mem, yv)
        save_run(d, model=f"ensemble_greedy_{pool}", seed=0, proba_val=pva, proba_test=pte, input="mixed",
                 params={"weights": w, "selection": "Caruana greedy w/ replacement on val macro-F1 (val-tuned rule)"})
        oof, pt, info = stack(mem, yv)
        save_run(d, model=f"ensemble_stack_{pool}", seed=0, proba_val=oof, proba_test=pt, input="mixed", params=info)
        print(pool, "greedy weights:", json.dumps(w))


if __name__ == "__main__":
    main()
