"""Random (row-level) split vs Chuck's group-aware split (identical feature profiles kept together), 11/29.

    python -m analysis.compare_splits --group-root ~/cap5610/a3_groupsplit [--label 3class]

Reads results/summary_<label>.csv of this checkout (random split) and of the group-split checkout, matches the main
configs (tag "", random layouts pooled), and writes
  results/split_comparison_<label>.csv / .tex   test macro-F1 (val-tuned rule and argmax) on both splits, difference
  figures/split_comparison_<label>.pdf          dumbbell plot per config
  results/split_overview.txt                    sizes, class counts, profile overlap and conflicting-label profiles
The two test sets contain different rows, so the comparison is unpaired: the sd over seeds is the noise reference.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_summary(root: Path, label: str) -> dict:
    f = root / "results" / f"summary_{label}.csv"
    if not f.exists():
        return {}
    rows = [r for r in csv.DictReader(open(f)) if not r["tag"]]
    out = {r["config"]: r for r in rows if not r["input"].startswith("random:")}
    rnd = [r for r in rows if r["input"].startswith("random:")]
    if rnd:
        f1 = np.array([float(r["test_f1_tuned"]) for r in rnd]); fa = np.array([float(r["test_f1_argmax"]) for r in rnd])
        out["cnn_small[random layouts]"] = {"config": "cnn_small[random layouts]", "family": "cnn_image", "model": "cnn_small",
                                           "input": f"random ({len(rnd)} layouts)", "n_seeds": str(len(rnd)),
                                           "val_f1_tuned": str(np.mean([float(r["val_f1_tuned"]) for r in rnd])),
                                           "test_f1_tuned": str(f1.mean()), "test_f1_tuned_sd": str(f1.std(ddof=1) if len(f1) > 1 else 0),
                                           "test_f1_argmax": str(fa.mean()), "test_f1_argmax_sd": str(fa.std(ddof=1) if len(fa) > 1 else 0),
                                           "test_auroc": "nan"}
    return out


def overview(group_root: Path) -> str:
    from common.data import load_3class_labels, load_raw
    X, _ = load_raw()
    y = load_3class_labels(X)
    g = pd.MultiIndex.from_frame(X).factorize()[0]
    lab = pd.Series(y).groupby(g).nunique()
    conflict = lab.index[lab > 1]
    lines = [f"rows {len(X)}, distinct 21-feature profiles {g.max() + 1}, profiles seen more than once "
             f"{int((np.bincount(g) > 1).sum())}",
             f"profiles with conflicting Diabetes_012 labels: {len(conflict)} (rows in them: {int(np.isin(g, conflict).sum())})"]
    # Bayes ceiling inside duplicated profiles: even a perfect lookup table must miss the minority labels there.
    df = pd.DataFrame({"g": g, "y": y})
    cnt = df.groupby(["g", "y"]).size().unstack(fill_value=0)
    lines.append(f"rows that no classifier can get right (minority label inside a conflicting profile): "
                 f"{int((cnt.sum(1) - cnt.max(1)).sum())}")
    for name, root in (("random", ROOT), ("group", group_root)):
        idx = {s: np.load(root / "splits" / f"{s}_idx.npy") for s in ("train", "val", "test")}
        gs = {s: set(g[ii]) for s, ii in idx.items()}
        lines.append(f"[{name} split] " + " | ".join(f"{s} n={len(ii)} counts={np.bincount(y[ii], minlength=3).tolist()}"
                                                    for s, ii in idx.items()))
        te_in_tr = np.isin(g[idx["test"]], list(gs["train"]))
        lines.append(f"[{name} split] profiles shared train/val {len(gs['train'] & gs['val'])}, train/test "
                     f"{len(gs['train'] & gs['test'])}, val/test {len(gs['val'] & gs['test'])}; test rows whose exact profile "
                     f"is in train: {int(te_in_tr.sum())} ({100 * te_in_tr.mean():.1f}%)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-root", required=True)
    ap.add_argument("--label", nargs="+", default=["3class", "binary"])
    a = ap.parse_args()
    groot = Path(a.group_root).expanduser()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    txt = overview(groot)
    (ROOT / "results" / "split_overview.txt").write_text(txt + "\n")
    print(txt)
    for label in a.label:
        R, G = read_summary(ROOT, label), read_summary(groot, label)
        common = [c for c in R if c in G and not R[c]["model"].startswith("ensemble")]
        common += [c for c in R if c in G and R[c]["model"].startswith("ensemble")]
        if not common:
            print(f"{label}: no configs in both splits"); continue
        rows = []
        for c in common:
            r, g = R[c], G[c]
            row = {"config": c, "family": r["family"], "n_seeds_random": r["n_seeds"], "n_seeds_group": g["n_seeds"]}
            for k in ("test_f1_tuned", "test_f1_argmax"):
                row[f"random_{k}"], row[f"random_{k}_sd"] = float(r[k]), float(r[k + "_sd"])
                row[f"group_{k}"], row[f"group_{k}_sd"] = float(g[k]), float(g[k + "_sd"])
                row[f"delta_{k}"] = float(g[k]) - float(r[k])
            row["random_auroc"], row["group_auroc"] = float(r.get("test_auroc") or "nan"), float(g.get("test_auroc") or "nan")
            row["random_val_f1_tuned"], row["group_val_f1_tuned"] = float(r["val_f1_tuned"]), float(g["val_f1_tuned"])
            rows.append(row)
        rows.sort(key=lambda x: -x["random_test_f1_tuned"])
        out = ROOT / "results" / f"split_comparison_{label}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        d = np.array([x["delta_test_f1_tuned"] for x in rows])
        print(f"{label}: {len(rows)} configs; group - random test macro-F1 (val-tuned): mean {d.mean():+.4f}, "
              f"min {d.min():+.4f}, max {d.max():+.4f}; wrote {out}")
        # best-by-validation config on each split
        for nm, S in (("random", R), ("group", G)):
            b = max((v for v in S.values() if not v["input"].startswith("random (")), key=lambda v: float(v["val_f1_tuned"]))
            print(f"  best by val on {nm} split: {b['config']} test F1 {float(b['test_f1_tuned']):.4f}")
        tex = ROOT / "results" / f"split_comparison_{label}.tex"
        with open(tex, "w") as fh:
            fh.write("% generated by analysis/compare_splits.py; test macro-F1, val-tuned rule; mean $\\pm$ sd over seeds\n")
            fh.write("\\begin{tabular}{lccc}\n\\toprule\nConfig & Random split & Group-aware split & $\\Delta$ \\\\\n\\midrule\n")
            for x in rows:
                fh.write(f"{x['config'].replace('_', chr(92) + '_')} & {x['random_test_f1_tuned']:.3f}$\\pm${x['random_test_f1_tuned_sd']:.3f} & "
                         f"{x['group_test_f1_tuned']:.3f}$\\pm${x['group_test_f1_tuned_sd']:.3f} & {x['delta_test_f1_tuned']:+.3f} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        rr = rows[::-1]
        plt.figure(figsize=(6.5, 0.27 * len(rr) + 1.2))
        yy = np.arange(len(rr))
        for i, x in enumerate(rr):
            plt.plot([x["random_test_f1_tuned"], x["group_test_f1_tuned"]], [i, i], "-", color="0.75", zorder=1)
        plt.errorbar([x["random_test_f1_tuned"] for x in rr], yy, xerr=[x["random_test_f1_tuned_sd"] for x in rr],
                     fmt="o", color="tab:blue", ms=4, label="random split (row-level, 3-class stratified)")
        plt.errorbar([x["group_test_f1_tuned"] for x in rr], yy, xerr=[x["group_test_f1_tuned_sd"] for x in rr],
                     fmt="s", color="tab:orange", ms=4, label="group-aware split (identical profiles kept together)")
        plt.yticks(yy, [x["config"] for x in rr], fontsize=7)
        plt.xlabel("test macro-F1 (val-tuned rule), mean $\\pm$ sd over seeds")
        plt.legend(fontsize=7, loc="lower right"); plt.title(f"Random vs group-aware split ({label})", fontsize=9)
        plt.tight_layout(); plt.savefig(ROOT / "figures" / f"split_comparison_{label}.pdf"); plt.close()


if __name__ == "__main__":
    main()
