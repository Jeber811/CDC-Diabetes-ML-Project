"""Architecture / pipeline figure for report section 2.2 (rubric asks for an architecture visualization).

    python -m analysis.figure_pipeline          # -> figures/pipeline.pdf and figures/pipeline.png

Uses one real test row (a diabetes case) and the actual learned layouts saved with the seed-0 runs, so the small
images are what the CNNs really see.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analysis.runs_io import ROOT
from common.data import FEATURES, load_split
from nn.layouts import render_nctd

FIG = ROOT / "figures"


def layout_image(run, x):
    lay = json.loads((ROOT / "runs" / run / "layout.json").read_text())
    H, W, pos = lay["H"], lay["W"], np.array(lay["pos"])
    img, cnt = np.zeros((H, W)), np.zeros((H, W))
    for j, (r, c) in enumerate(pos):
        img[r, c] += x[j]; cnt[r, c] += 1
    img = np.where(cnt > 0, img / np.maximum(cnt, 1), np.nan)
    return img


def box(fig, x, y, w, h, text, fc, fs=7.5, bold=False):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006", transform=fig.transFigure,
                                      fc=fc, ec="0.35", lw=0.8, zorder=-10))   # behind the image axes
    fig.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
             fontweight="bold" if bold else "normal", wrap=True)


def arrow(fig, p, q, style="-|>", ls="-", color="0.25", text=None, tpos=None, fs=6.5, rad=0.0):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style, mutation_scale=9,
                                       lw=0.9, ls=ls, color=color, zorder=10, connectionstyle=f"arc3,rad={rad}"))
    if text:
        fig.text(*(tpos or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.015)), text, ha="center", fontsize=fs, color=color)


def main():
    d = load_split("3class")
    i = int(np.where(d["y_test"] == 2)[0][7])
    x = d["X_test"][i]
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("white")

    fig = plt.figure(figsize=(10, 4.4))
    # ---- 1. tabular row
    ax = fig.add_axes([0.035, 0.12, 0.035, 0.76])
    ax.imshow(x[:, None], cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(21)); ax.set_yticklabels(FEATURES, fontsize=4.6); ax.set_xticks([])
    fig.text(0.052, 0.93, "Survey row\n$\\mathbf{x}\\in[0,1]^{21}$", ha="center", fontsize=7.5, fontweight="bold")

    # ---- 2. converters
    fig.text(0.31, 0.955, "Tabular-to-image converters (fit on train)", ha="center", fontsize=8, fontweight="bold")
    box(fig, 0.15, 0.50, 0.32, 0.42, "", "#eef4fb")
    fig.text(0.31, 0.885, "Layout-based: fixed pixel per feature,  $\\mathrm{vec}\\,I=A_\\pi\\mathbf{x}$", ha="center", fontsize=7)
    for k, (run, title) in enumerate([("3class__hand__cnn_small__s0", "hand 5x5"),
                                      ("3class__igtd__cnn_small__s0", "IGTD 5x5"),
                                      ("3class__deepinsight-tsne-7__cnn_small__s0", "DeepInsight 7x7")]):
        a = fig.add_axes([0.165 + k * 0.102, 0.585, 0.085, 0.27])
        a.imshow(layout_image(run, x), cmap=cmap, vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
        a.set_title(title, fontsize=6.5, pad=2)
    fig.text(0.31, 0.525, "also: risk-centred, anti-IGTD (control), 20 random layouts (control)", ha="center",
             fontsize=6.3, style="italic")
    box(fig, 0.15, 0.255, 0.32, 0.21, "", "#fbf1e8")
    fig.text(0.24, 0.43, "Value-drawing:\nrow drawn as a pattern", ha="center", va="top", fontsize=7)
    a = fig.add_axes([0.355, 0.27, 0.1, 0.18])
    a.imshow(render_nctd(x[None])[0, 0], cmap="viridis"); a.set_xticks([]); a.set_yticks([]); a.set_title("NCTD", fontsize=6.5, pad=2)
    box(fig, 0.15, 0.08, 0.32, 0.12, "No image: raw 21-value vector", "#f2f2f2", fs=7)

    # ---- 3. models
    box(fig, 0.53, 0.50, 0.17, 0.42, "CNNs $f_\\theta(I)$\n\nSmall CNN (2 conv, ~20k)\nMedeiros CNN\nWang CNN (4 conv + GAP)\n\n"
        "weighted cross-entropy,\nearly stop on val", "#e8f5e9", fs=6.8)
    box(fig, 0.53, 0.08, 0.17, 0.38, "Tabular models\n\nMLP (3x64)\nXGBoost\nLR, k-NN, Naive Bayes,\nSVM, CART, RF", "#f3e9f7", fs=6.8)
    for y0 in (0.71, 0.36):
        arrow(fig, (0.47, y0), (0.53, 0.71 if y0 == 0.71 else 0.66))
    arrow(fig, (0.47, 0.14), (0.53, 0.27))
    arrow(fig, (0.075, 0.5), (0.15, 0.71)); arrow(fig, (0.075, 0.45), (0.15, 0.36)); arrow(fig, (0.075, 0.35), (0.15, 0.14))

    # ---- 4. outputs
    box(fig, 0.75, 0.66, 0.22, 0.18, "class probabilities\n$\\hat{\\mathbf{p}}=\\mathrm{softmax}(f_\\theta)$ (3 to 5 seeds)", "#ffffff", fs=7)
    box(fig, 0.75, 0.40, 0.22, 0.18, "Ensembles on val probabilities\ngreedy selection / stacking", "#fff7d6", fs=7)
    box(fig, 0.75, 0.13, 0.22, 0.19, "val-tuned decision rule\n$\\hat y=\\arg\\max_k s_k\\hat p_k$\nno / prediabetes / diabetes",
        "#ffe9e9", fs=7, bold=False)
    arrow(fig, (0.70, 0.75), (0.75, 0.75)); arrow(fig, (0.70, 0.27), (0.75, 0.70))
    arrow(fig, (0.86, 0.66), (0.86, 0.58)); arrow(fig, (0.86, 0.40), (0.86, 0.32))
    fig.text(0.86, 0.04, "test set evaluated once; paired bootstrap + McNemar", ha="center", fontsize=6.3, style="italic")

    # ---- 5. interpretation
    arrow(fig, (0.615, 0.925), (0.075, 0.985), style="-|>", ls="--", color="tab:red", rad=0.18)
    fig.text(0.36, 1.075, "Integrated Gradients through $A_\\pi$: attribution per feature (interpretation)",
             ha="center", fontsize=6.6, color="tab:red")

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "pipeline.pdf", bbox_inches="tight")
    fig.savefig(FIG / "pipeline.png", dpi=170, bbox_inches="tight")
    print("wrote", FIG / "pipeline.pdf")


if __name__ == "__main__":
    main()
