"""Integrated-Gradients heatmaps for the image CNNs (Jake's contribution list: "heatmaps"); plain torch, no captum needed.

    python -m analysis.heatmaps --label 3class

Layout-based inputs are a fixed linear map x (21 scaled features) -> image, so IG is taken w.r.t. x THROUGH the layout:
attributions land on features exactly, even when DeepInsight puts two features on one pixel. Pixel heatmaps are the same
attributions placed at each feature's pixel. NCTD (value-drawing) is not linear in x, so it gets pixel-level IG only.
Baseline = mean training row (scaled); 32 Riemann steps; target = each row's true class; up to 1000 test rows per class;
seed-0 run of each config (tag ""). Writes:
  results/ig_features_<label>.csv        mean |IG| per (config, class, feature), normalised to sum 1 per (config, class)
  results/ig_rank_agreement_<label>.csv  Spearman rho between configs' feature rankings (do layouts change what CNNs use?)
  figures/ig_features_<label>.pdf        configs x features heatmap (all classes pooled)
  figures/ig_pixels_<label>_<input>.pdf  per-class pixel heatmaps with feature names (hand, igtd, deepinsight, nctd)
"""
from __future__ import annotations

import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from analysis.runs_io import ROOT
from common.data import FEATURES, load_split
from nn.models import build

FIG = ROOT / "figures"
CONFIGS = [("raw", "mlp"), ("hand", "cnn_small"), ("risk", "cnn_small"), ("anti", "cnn_small"), ("igtd", "cnn_small"),
           ("deepinsight:tsne:7", "cnn_small"), ("random:0", "cnn_small"), ("random:1", "cnn_small"),
           ("deepinsight:tsne:7", "cnn_medeiros"), ("hand", "cnn_wang"), ("igtd", "cnn_wang"), ("nctd", "cnn_wang")]


def layout_matrix(lay):
    """(H*W, F) matrix A with image_flat = A @ x (pixel = mean of the features placed on it)."""
    H, W, pos = lay["H"], lay["W"], np.array(lay["pos"])
    flat = pos[:, 0] * W + pos[:, 1]
    A = np.zeros((H * W, len(flat)), np.float32)
    A[flat, np.arange(len(flat))] = 1.0
    A /= np.maximum(A.sum(1, keepdims=True), 1)
    return A, H, W


def integrated_gradients(f, x, base, target, steps=32):
    """f: (n, ...) -> logits. Returns IG attributions shaped like x."""
    total = torch.zeros_like(x)
    for a in (torch.arange(steps, dtype=x.dtype) + 0.5) / steps:
        xi = (base + a * (x - base)).requires_grad_(True)
        out = torch.log_softmax(f(xi), 1).gather(1, target[:, None]).sum()
        total += torch.autograd.grad(out, xi)[0]
    return (x - base) * total / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="3class")
    ap.add_argument("--per-class", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(4)
    d = load_split(a.label)
    names, K = d["class_names"], len(d["class_names"])
    rng = np.random.default_rng(0)
    sel = np.concatenate([rng.choice(np.where(d["y_test"] == k)[0], min(a.per_class, (d["y_test"] == k).sum()), replace=False)
                          for k in range(K)])
    x_np, y_np = d["X_test"][sel], d["y_test"][sel]
    base_np = d["X_train"].mean(0, keepdims=True)
    feat_rows, imp = [], {}
    for inp, model in CONFIGS:
        rd = ROOT / "runs" / f"{a.label}__{inp.replace(':', '-')}__{model}__s0"
        if not (rd / "model.pt").exists():
            print("skip (no run):", rd.name); continue
        y = torch.as_tensor(y_np)
        if inp == "nctd":
            from nn.layouts import render_nctd
            xi, bi = render_nctd(x_np), render_nctd(base_np)
            net = build(model, xi.shape[1:], K); net.load_state_dict(torch.load(rd / "model.pt", map_location="cpu")); net.eval()
            att = integrated_gradients(net, torch.as_tensor(xi), torch.as_tensor(bi), y).detach().numpy()   # (n,1,H,W)
            pix = {k: np.abs(att[y_np == k]).mean(0)[0] for k in range(K)}
            fig, ax = plt.subplots(1, K, figsize=(3 * K, 3))
            for k in range(K):
                ax[k].imshow(pix[k], cmap="magma"); ax[k].set_title(names[k], fontsize=8); ax[k].axis("off")
            fig.suptitle(f"IG |attribution|, NCTD + {model} ({a.label})", fontsize=9)
            plt.tight_layout(); FIG.mkdir(exist_ok=True); plt.savefig(FIG / f"ig_pixels_{a.label}_nctd.pdf"); plt.close()
            continue
        if inp == "raw":
            net = build(model, x_np.shape[1:], K)
            f = net
        else:
            lay = json.loads((rd / "layout.json").read_text())
            A, H, W = layout_matrix(lay)
            At = torch.as_tensor(A)
            net = build(model, (1, H, W), K)
            f = lambda x, net=net, At=At, H=H, W=W: net((x @ At.T).reshape(len(x), 1, H, W))
        net.load_state_dict(torch.load(rd / "model.pt", map_location="cpu")); net.eval()
        att = np.abs(integrated_gradients(f, torch.as_tensor(x_np), torch.as_tensor(base_np), y).detach().numpy())  # (n, F)
        cfgname = f"{model}[{inp}]"
        per_class = {}
        for k in range(K):
            v = att[y_np == k].mean(0); v = v / v.sum()
            per_class[k] = v
            feat_rows += [{"config": cfgname, "class": names[k], "feature": FEATURES[j], "importance": float(v[j])}
                          for j in range(len(FEATURES))]
        pooled = att.mean(0); imp[cfgname] = pooled / pooled.sum()
        if inp in ("hand", "igtd", "deepinsight:tsne:7") and model == "cnn_small":
            fig, ax = plt.subplots(1, K, figsize=(3.4 * K, 3.4))
            for k in range(K):
                g = np.zeros((H, W)); lab = [["" for _ in range(W)] for _ in range(H)]
                for j, (r, c) in enumerate(lay["pos"]):
                    g[r, c] += per_class[k][j]; lab[r][c] = (lab[r][c] + "+" if lab[r][c] else "") + FEATURES[j][:8]
                ax[k].imshow(g, cmap="magma")
                for r in range(H):
                    for c in range(W):
                        if lab[r][c]:
                            ax[k].text(c, r, lab[r][c], ha="center", va="center", fontsize=4.5,
                                       color="white" if g[r, c] < g.max() * 0.6 else "black")
                ax[k].set_title(names[k], fontsize=8); ax[k].axis("off")
            fig.suptitle(f"IG importance per pixel: {inp} + {model} ({a.label})", fontsize=9)
            plt.tight_layout(); FIG.mkdir(exist_ok=True)
            plt.savefig(FIG / f"ig_pixels_{a.label}_{inp.split(':')[0]}.pdf"); plt.close()
        print(cfgname, "top-5:", [FEATURES[j] for j in np.argsort(-imp[cfgname])[:5]], flush=True)

    out = ROOT / "results" / f"ig_features_{a.label}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "class", "feature", "importance"]); w.writeheader(); w.writerows(feat_rows)
    cfgs = list(imp)
    with open(ROOT / "results" / f"ig_rank_agreement_{a.label}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["config"] + cfgs)
        for c1 in cfgs:
            w.writerow([c1] + [f"{spearmanr(imp[c1], imp[c2])[0]:.3f}" for c2 in cfgs])
    if cfgs:
        M = np.array([imp[c] for c in cfgs])
        order = np.argsort(-M.mean(0))
        plt.figure(figsize=(9, 0.35 * len(cfgs) + 1.8))
        plt.imshow(M[:, order], cmap="viridis", aspect="auto")
        plt.xticks(range(len(FEATURES)), [FEATURES[j] for j in order], rotation=70, fontsize=6)
        plt.yticks(range(len(cfgs)), cfgs, fontsize=7); plt.colorbar(label="share of |IG|")
        plt.title(f"Which features do the networks use? (IG, test rows, {a.label})", fontsize=9)
        plt.tight_layout(); plt.savefig(FIG / f"ig_features_{a.label}.pdf"); plt.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
