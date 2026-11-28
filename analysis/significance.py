"""Paired significance tests on the TEST set (identical rows for every model thanks to the shared split).

    python -m analysis.significance --label 3class

Per config: seed-averaged probabilities, val-tuned decision rule (fit on val, applied to test).
Reference = the config with the best VALIDATION macro-F1 (val-tuned rule). Every other main config is compared with it:
  - McNemar exact test on per-row correctness (scipy binomtest on the discordant pairs)
  - paired bootstrap (2000 resamples of test rows) of the macro-F1 difference: 95% CI and two-sided p
  Holm correction across the comparisons. Also the targeted research-question pairs (best CNN vs best classical, etc.).
Writes results/significance_<label>.csv.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.stats import binomtest

from analysis.runs_io import ROOT, config_name, family, fast_macro_f1, load_runs
from common.data import load_split
from common.metrics import predict, tune_class_scale


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def compare(y, pa, pb, K, rng, B=2000):
    ca, cb = pa == y, pb == y
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    p_mc = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    diff = fast_macro_f1(y, pa, K) - fast_macro_f1(y, pb, K)
    n = len(y)
    boots = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        boots[b] = fast_macro_f1(y[i], pa[i], K) - fast_macro_f1(y[i], pb[i], K)
    p_boot = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"macro_f1_diff": diff, "ci95_lo": lo, "ci95_hi": hi, "p_bootstrap": p_boot,
            "mcnemar_a_right_b_wrong": n10, "mcnemar_a_wrong_b_right": n01, "p_mcnemar": p_mc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="3class")
    a = ap.parse_args()
    d = load_split(a.label)
    yv, yt = d["y_val"], d["y_test"]
    K = len(d["class_names"])
    cfg = {}
    for key, runs in load_runs(a.label, include_tags=False).items():
        if key[0].startswith("random:"):
            continue
        pva = np.mean([r["pva"] for r in runs], 0); pte = np.mean([r["pte"] for r in runs], 0)
        s = tune_class_scale(yv, pva)
        cfg[config_name(key)] = {"fam": family(key[0], key[1]), "val": fast_macro_f1(yv, predict(pva, s), K),
                                 "pred": predict(pte, s)}
    names = sorted(cfg, key=lambda n: -cfg[n]["val"])
    ref = names[0]
    rng = np.random.default_rng(0)
    rows = []
    for n in names[1:]:
        rows.append({"comparison": "vs_best_by_val", "a": ref, "b": n, **compare(yt, cfg[ref]["pred"], cfg[n]["pred"], K, rng)})
    adj = holm(np.array([r["p_bootstrap"] for r in rows]))
    adj_mc = holm(np.array([r["p_mcnemar"] for r in rows]))
    for r, p1, p2 in zip(rows, adj, adj_mc):
        r["p_bootstrap_holm"], r["p_mcnemar_holm"] = p1, p2

    def best(fams):
        c = [n for n in names if cfg[n]["fam"] in fams]
        return c[0] if c else None
    targeted = [("best_cnn_vs_best_classical", best({"cnn_image"}), best({"classical"})),
                ("best_cnn_vs_xgb", best({"cnn_image"}), best({"boosting"})),
                ("best_cnn_vs_mlp", best({"cnn_image"}), best({"nn_tabular"})),
                ("ens_all_vs_ens_classical", next((n for n in names if n.startswith("ensemble_greedy_all")), None),
                 next((n for n in names if n.startswith("ensemble_greedy_classical")), None)),
                ("best_ensemble_vs_best_single", best({"ensemble"}),
                 best({"classical", "boosting", "nn_tabular", "cnn_image"})),
                # Jake's direction "ensemble stacking vs top ML models"
                ("stack_all_vs_best_ml", next((n for n in names if n.startswith("ensemble_stack_all")), None),
                 best({"classical", "boosting"})),
                ("stack_cnn_vs_best_ml", next((n for n in names if n.startswith("ensemble_stack_cnn")), None),
                 best({"classical", "boosting"})),
                ("stack_cnn_vs_best_cnn", next((n for n in names if n.startswith("ensemble_stack_cnn")), None),
                 best({"cnn_image"}))]
    for tag, x, y_ in targeted:
        if x and y_:
            rows.append({"comparison": tag, "a": x, "b": y_, **compare(yt, cfg[x]["pred"], cfg[y_]["pred"], K, rng)})
    out = ROOT / "results" / f"significance_{a.label}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"reference (best val): {ref}; wrote {out}")
    for r in rows[-len(targeted):]:
        print(r["comparison"], r["a"], "-", r["b"], f"dF1={r['macro_f1_diff']:+.4f} [{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}]",
              f"p_boot={r['p_bootstrap']:.4f} p_mcnemar={r['p_mcnemar']:.4g}")


if __name__ == "__main__":
    main()
