"""Tabular-to-image layouts: each feature gets a fixed (row, col) pixel.

A Layout maps the 21 features to pixels of an H x W grid; `render` turns scaled rows
(n, 21) in [0, 1] into images (n, 1, H, W). Unused pixels are 0.
All data-driven layouts are fit on TRAINING rows only.

Families (our framing; Wang et al. 2026 contrast only IGTD vs NCTD):
  layout-based:   random, hand, deepinsight, igtd   (this file)
  value-drawing:  nctd                              (render_nctd below)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common.data import FEATURES

IGTD_DIR = Path(__file__).resolve().parent / "third_party" / "igtd"   # official code (github.com/zhuyitan/IGTD), vendored + patched


@dataclass
class Layout:
    name: str
    H: int
    W: int
    pos: np.ndarray                      # (F, 2) int: row, col for feature f
    info: dict = field(default_factory=dict)

    def render(self, X: np.ndarray) -> np.ndarray:
        """(n, F) -> (n, 1, H, W) float32. Overlapping features are averaged (DeepInsight behavior)."""
        n = X.shape[0]
        img = np.zeros((n, self.H * self.W), np.float32)
        flat = self.pos[:, 0] * self.W + self.pos[:, 1]
        counts = np.bincount(flat, minlength=self.H * self.W).astype(np.float32)
        np.add.at(img.T, flat, X.T.astype(np.float32))   # sum features landing on each pixel
        img /= np.maximum(counts, 1)[None, :]
        return img.reshape(n, 1, self.H, self.W)

    def n_overlapped_features(self) -> int:
        _, inv, cnt = np.unique(self.pos[:, 0] * self.W + self.pos[:, 1], return_inverse=True, return_counts=True)
        return int((cnt[inv] > 1).sum())

    def grid_names(self) -> list[list[str]]:
        g = [["" for _ in range(self.W)] for _ in range(self.H)]
        for f, (r, c) in enumerate(self.pos):
            g[r][c] = (g[r][c] + "+" if g[r][c] else "") + FEATURES[f]
        return g

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "H": self.H, "W": self.W, "pos": self.pos.tolist(), "info": self.info})


def _grid_shape(F: int) -> tuple[int, int]:
    s = int(np.ceil(np.sqrt(F)))
    return s, s                          # 21 features -> 5x5 (4 empty pixels)


def random_layout(seed: int, F: int = len(FEATURES)) -> Layout:
    H, W = _grid_shape(F)
    cells = np.random.default_rng(seed).permutation(H * W)[:F]
    return Layout(f"random_s{seed}", H, W, np.stack([cells // W, cells % W], 1), {"seed": seed})


# Hand-grouped by medical domain (Jake to review). One row per domain where possible.
HAND_GRID = [
    ["HighBP", "HighChol", "BMI", "Stroke", "HeartDiseaseorAttack"],        # cardiometabolic
    ["CholCheck", "GenHlth", "PhysHlth", "DiffWalk", "MentHlth"],          # general / physical health
    ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"],  # lifestyle
    ["AnyHealthcare", "NoDocbcCost", "Income", "Education", None],         # access / socioeconomic
    ["Age", "Sex", None, None, None],                                      # demographics
]


# Risk-centred (approved by Jake 11/19): the ADA diabetes risk-test items available in the data (Age, Sex, HighBP,
# PhysActivity, BMI; Bang et al. 2009) plus closely related conditions (HighChol, HeartDiseaseorAttack) and PhysHlth fill
# the centre 3x3, where pixels have the most neighbours; self-rated health (GenHlth; Idler & Benyamini 1997) sits at the
# very centre. Lifestyle, socioeconomic and access-to-care features form the outer ring.
RISK_GRID = [
    ["Smoker", "Fruits", "Veggies", "HvyAlcoholConsump", "Stroke"],
    ["Education", "HighChol", "Age", "HighBP", "CholCheck"],
    ["Income", "Sex", "GenHlth", "BMI", "DiffWalk"],
    ["NoDocbcCost", "HeartDiseaseorAttack", "PhysActivity", "PhysHlth", "MentHlth"],
    ["AnyHealthcare", None, None, None, None],
]


def grid_layout(name: str, grid) -> Layout:
    pos = np.zeros((len(FEATURES), 2), int)
    seen = set()
    for r, row in enumerate(grid):
        for c, f in enumerate(row):
            if f:
                assert f not in seen, f"{f} placed twice"
                pos[FEATURES.index(f)] = (r, c); seen.add(f)
    assert seen == set(FEATURES), f"{name} grid misses {set(FEATURES) - seen}"
    return Layout(name, len(grid), len(grid[0]), pos)


def hand_layout() -> Layout:
    return grid_layout("hand", HAND_GRID)


def risk_layout() -> Layout:
    return grid_layout("risk", RISK_GRID)


def deepinsight_layout(X_train: np.ndarray, pixels: int, method: str = "tsne", seed: int = 1701,
                       max_rows: int = 20000) -> Layout:
    """DeepInsight (Sharma et al. 2019) via pyDeepInsight: embed FEATURES in 2D, rotate to the minimum
    bounding rectangle, snap to a pixels x pixels grid. Fit on a training subsample (features are the points)."""
    from pyDeepInsight import ImageTransformer
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.manifold import TSNE
    F = X_train.shape[1]
    fe = {"tsne": TSNE(n_components=2, perplexity=min(5, F - 1), metric="cosine", init="random", random_state=seed),
          "pca": PCA(n_components=2, random_state=seed),
          "kpca": KernelPCA(n_components=2, kernel="rbf", random_state=seed)}[method]
    rng = np.random.default_rng(seed)
    sub = X_train[rng.choice(len(X_train), min(max_rows, len(X_train)), replace=False)]
    it = ImageTransformer(feature_extractor=fe, pixels=pixels)
    it.fit(sub)
    pos = np.asarray(it.coords(), dtype=int)       # (F, 2) pixel coords per feature
    lay = Layout(f"deepinsight_{method}_{pixels}", pixels, pixels, pos, {"method": method, "seed": seed})
    lay.info["overlapped_features"] = lay.n_overlapped_features()
    return lay


def deepinsight_overlap_table(X_train: np.ndarray, sizes=range(5, 13), methods=("tsne", "pca", "kpca")) -> list[dict]:
    """Medeiros et al. 2023's Conversion Quality Analysis: % overlapped features per (method, size)."""
    rows = []
    for m in methods:
        for p in sizes:
            lay = deepinsight_layout(X_train, p, m)
            occupied = len(np.unique(lay.pos[:, 0] * p + lay.pos[:, 1]))
            rows.append({"method": m, "pixels": p, "overlapped_features_pct": 100 * lay.n_overlapped_features() / len(lay.pos),
                         "overlapped_pixels": int(len(lay.pos) - occupied)})
    return rows


def igtd_layout(X_train: np.ndarray, fea_dist: str = "Pearson", err: str = "abs", max_step: int = 1000,
                val_step: int = 100, min_gain: float = 1e-5, seed: int = 1, anti: bool = False) -> Layout:
    """IGTD (Zhu et al. 2021) on the RAW 21 features using the official functions.
    Settings follow Medeiros et al. 2023 Table 4 (max_step 1000, val_step 100, min_gain 1e-5, switch_t 0).
    anti=True reverses the pixel-distance ranking, so IGTD places the MOST similar features FARTHEST apart
    (a deliberately bad arrangement used as a control)."""
    sys.path.insert(0, str(IGTD_DIR))
    for alias, typ in (("int", int), ("str", str)):   # official code predates NumPy 1.24, which removed np.int / np.str
        if alias not in np.__dict__:
            setattr(np, alias, typ)
    import IGTD_Functions as ig
    F = X_train.shape[1]
    H, W = _grid_shape(F)
    rank_f, _ = ig.generate_feature_distance_ranking(X_train, method=fea_dist)
    (rows, cols), rank_img = ig.generate_matrix_distance_ranking(H, W, method="Euclidean", num=F)
    if anti:   # off-diagonal ranks r -> (max + 1 - r): nearest pixels now "match" the least similar feature pairs
        rank_img = np.where(rank_img > 0, rank_img.max() + 1 - rank_img, 0)
    import shutil, tempfile
    tmp = tempfile.mkdtemp(prefix="igtd_")            # the official code always writes into save_folder
    try:
        index, errs, _ = ig.IGTD(rank_f, rank_img, err_measure=err, max_step=max_step, switch_t=0,
                                 val_step=val_step, min_gain=min_gain, random_state=seed, save_folder=tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    best = np.asarray(index)[int(np.argmin(errs))]   # best[k] = feature placed at pixel k (row-major)
    pos = np.zeros((F, 2), int)
    pos[best, 0], pos[best, 1] = rows, cols
    name = ("anti_" if anti else "") + f"igtd_{fea_dist.lower()}"
    return Layout(name, H, W, pos, {"fea_dist": fea_dist, "err": err, "anti": anti,
                  "final_error": float(np.min(errs)), "initial_error": float(errs[0])})


def render_nctd(X: np.ndarray) -> np.ndarray:
    """NCTD (Alenizy & Berri 2025) as described by Wang et al. 2026: copy the row N times with a cumulative
    one-step left circular shift (N x N), then tile 2x2 -> (n, 1, 2N, 2N). Depends on column order."""
    n, N = X.shape
    idx = (np.arange(N)[None, :] + np.arange(N)[:, None]) % N          # row i = features shifted left by i
    sq = X[:, idx]                                                     # (n, N, N)
    return np.tile(sq, (1, 2, 2))[:, None].astype(np.float32)


def make_layout(spec: str, X_train: np.ndarray | None = None) -> Layout:
    """spec examples: 'random:3', 'hand', 'risk', 'deepinsight:tsne:7', 'igtd', 'anti'."""
    kind, *args = spec.split(":")
    if kind == "random":
        return random_layout(int(args[0]))
    if kind == "hand":
        return hand_layout()
    if kind == "risk":
        return risk_layout()
    if kind == "anti":
        return igtd_layout(X_train, fea_dist=args[0] if args else "Pearson", anti=True)
    if kind == "deepinsight":
        return deepinsight_layout(X_train, int(args[1]) if len(args) > 1 else 7, args[0] if args else "tsne")
    if kind == "igtd":
        return igtd_layout(X_train, fea_dist=args[0] if args else "Pearson")
    raise ValueError(spec)
