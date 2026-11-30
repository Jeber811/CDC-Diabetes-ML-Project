"""Shared data loading + the group's train/val/test split.

The split reproduces the group notebooks ("CDC Diabetes Health Indicators.ipynb" after
werbler's 11/23 Kaggle switch, and "CDC_Diabetes_KNN.ipynb") exactly: two stratified
train_test_split calls, random_state=42, 70/15/15, stratified on the 3-class Diabetes_012
label. It saves the row indices to splits/*.npy. Everyone should load the split through
`load_split()` so all models train and test on identical rows.
(Until 11/27 the split was stratified on the UCI binary label; runs on that split are in
old_split_1127/ and are NOT row-comparable with the current split.)

Group-aware split (11/29, werbler/Chuck's notebook cell "Group Aware Stratified Split"): rows with an identical
21-feature profile share a group and never cross train/val/test (StratifiedGroupKFold, 10 folds, shuffle, rs=42;
folds 3-9 -> train, folds 0-2 -> temp; temp split by a 2-fold StratifiedGroupKFold: fold0 test-part -> val, rest -> test).
It is written to splits/ only in the separate group-split checkout (~/cap5610/a3_groupsplit); splits/split_kind.txt
records which split a checkout uses, and load_split() returns it as d["split"].

Usage:
    python -m common.data --make-split          # one-time: fetch data, write splits/, print a summary
    python -m common.data --make-split --kind group   # Chuck's group-aware split (only in the group-split checkout!)
    from common.data import load_split
    d = load_split(label="binary")             # or label="3class" (needs the Kaggle diabetes_012 CSV)
    d["X_train"], d["y_train"], d["X_val"], ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "splits"
UCI_CSV = RAW / "cdc_uci891.csv"
KAGGLE_012_CSV = RAW / "diabetes_012_health_indicators_BRFSS2015.csv"
KAGGLE_012_REPO_CSV = ROOT / "diabetes_012_health_indicators_BRFSS2015.csv"   # committed to main by werbler 11/23
KAGGLE_ZIP = RAW / "kaggle_diabetes_health_indicators.zip"   # Kaggle alexteboul/diabetes-health-indicators-dataset

FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
CLASS_NAMES = {"binary": ["No diabetes", "Diabetes"],
               "3class": ["No diabetes", "Prediabetes", "Diabetes"],
               # Wang et al. 2026 definition: prediabetes merged INTO the positive class (15.8% positive)
               "binary_wang": ["No diabetes", "Prediabetes or diabetes"]}
SEED = 42


def load_raw() -> tuple[pd.DataFrame, pd.Series]:
    """UCI #891 features (21 cols, original row order) + Diabetes_binary. Cached as CSV."""
    if not UCI_CSV.exists():
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=891)
        df = d.data.features.copy()
        df["Diabetes_binary"] = d.data.targets["Diabetes_binary"].values
        RAW.mkdir(parents=True, exist_ok=True)
        df.to_csv(UCI_CSV, index=False)
    df = pd.read_csv(UCI_CSV)
    return df[FEATURES], df["Diabetes_binary"]


def load_3class_labels(X_uci: pd.DataFrame) -> np.ndarray:
    """Diabetes_012 labels (0 none, 1 prediabetes, 2 diabetes) from the Kaggle CSV.

    Only valid if the Kaggle file has the same rows in the same order as UCI; this is checked.
    """
    if KAGGLE_012_REPO_CSV.exists():
        k = pd.read_csv(KAGGLE_012_REPO_CSV)
    elif KAGGLE_012_CSV.exists():
        k = pd.read_csv(KAGGLE_012_CSV)
    elif KAGGLE_ZIP.exists():                      # read straight from the Kaggle download (no unzipping on the cluster)
        import zipfile
        with zipfile.ZipFile(KAGGLE_ZIP) as z, z.open(KAGGLE_012_CSV.name) as fh:
            k = pd.read_csv(fh)
    else:
        raise FileNotFoundError(f"Put the Kaggle archive at {KAGGLE_ZIP} (or the CSV at {KAGGLE_012_CSV})")
    feats = k[FEATURES].astype(np.int64).to_numpy()
    if feats.shape != X_uci.shape or not np.array_equal(feats, X_uci.to_numpy(np.int64)):
        raise ValueError("Kaggle diabetes_012 rows do not match UCI rows/order; cannot reuse the split")
    return k["Diabetes_012"].astype(np.int64).to_numpy()


def make_split(X: pd.DataFrame, y) -> dict[str, np.ndarray]:
    """Exactly the notebooks' split: 70% train, then the 30% split 50/50 into val/test.

    Pass the 3-class Diabetes_012 labels as y (the group split stratifies on them).
    """
    from sklearn.model_selection import train_test_split
    y = pd.Series(np.asarray(y), index=X.index)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
    return {"train": X_train.index.to_numpy(), "val": X_val.index.to_numpy(), "test": X_test.index.to_numpy()}


def make_group_split(X: pd.DataFrame, y) -> dict[str, np.ndarray]:
    """Chuck's group-aware split, copied from "CDC Diabetes Health Indicators.ipynb" (cells 20-21, commit a302db7).

    Groups = identical 21-feature profiles, so no profile appears in two parts. Stratified on Diabetes_012.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    y = pd.Series(np.asarray(y), index=X.index)
    groups = pd.MultiIndex.from_frame(X).factorize()[0]
    folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED).split(X, y, groups))
    train_idx = np.concatenate([folds[i][1] for i in range(3, 10)])
    temp_idx = np.concatenate([folds[i][1] for i in range(3)])
    X_temp, y_temp, groups_temp = X.iloc[temp_idx], y.iloc[temp_idx], groups[temp_idx]
    temp_folds = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED).split(X_temp, y_temp, groups_temp))
    val_idx, test_idx = temp_folds[0][1], temp_folds[0][0]
    return {"train": X.index.to_numpy()[train_idx], "val": X_temp.index.to_numpy()[val_idx],
            "test": X_temp.index.to_numpy()[test_idx]}


def split_kind() -> str:
    f = SPLITS / "split_kind.txt"
    return f.read_text().strip() if f.exists() else "random"


NOTEBOOK_SCALE_COLS = ["BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"]


def notebook_features(d: dict) -> dict:
    """The teammates' notebook preprocessing (KNN, SVM, MoG, ordinal LR): StandardScaler fit on TRAIN for the 7
    non-binary columns, binary columns left as 0/1. Returns {"train", "val", "test"} float arrays ("std7" input)."""
    from sklearn.preprocessing import StandardScaler
    cols = [FEATURES.index(c) for c in NOTEBOOK_SCALE_COLS]
    sc = StandardScaler().fit(d["X_train_raw"][:, cols])
    out = {}
    for s in ("train", "val", "test"):
        X = d[f"X_{s}_raw"].astype(np.float64).copy()
        X[:, cols] = sc.transform(X[:, cols])
        out[s] = np.ascontiguousarray(X)
    return out


def get_split_indices() -> dict[str, np.ndarray]:
    return {s: np.load(SPLITS / f"{s}_idx.npy") for s in ("train", "val", "test")}


def load_split(label: str = "binary", scale: str | None = "minmax") -> dict:
    """Return float32 feature arrays + int labels for train/val/test.

    scale="minmax": per-feature [0, 1] scaling fit on TRAIN ONLY (needed for image layouts / NNs).
    scale=None: raw integer codes (e.g. for trees or the hand-grouped layout).
    Also returns X_*_raw (unscaled) and the scaler stats (min, max).
    """
    X, y_bin = load_raw()
    if label == "binary":                 # UCI Diabetes_binary: diabetes vs (none + prediabetes)
        y = y_bin.to_numpy(np.int64)
    elif label == "3class":
        y = load_3class_labels(X)
    elif label == "binary_wang":          # (prediabetes + diabetes) vs none
        y = (load_3class_labels(X) > 0).astype(np.int64)
    else:
        raise ValueError(label)
    idx = get_split_indices()
    out = {"features": FEATURES, "class_names": CLASS_NAMES[label], "label": label, "split": split_kind()}
    Xn = X.to_numpy(np.float32)
    lo, hi = Xn[idx["train"]].min(0), Xn[idx["train"]].max(0)
    out["min"], out["max"] = lo, hi
    for s, ii in idx.items():
        out[f"X_{s}_raw"] = Xn[ii]
        out[f"X_{s}"] = np.clip((Xn[ii] - lo) / np.where(hi > lo, hi - lo, 1), 0, 1).astype(np.float32) if scale == "minmax" else Xn[ii]
        out[f"y_{s}"] = y[ii]
        out[f"idx_{s}"] = ii
    return out


def _summary(kind: str = "random"):
    X, y = load_raw()
    y3 = load_3class_labels(X)           # also checks Kaggle rows == UCI rows, same order
    print("Kaggle 012 rows match UCI order: OK")
    idx = make_split(X, y3) if kind == "random" else make_group_split(X, y3)   # both stratified on Diabetes_012
    SPLITS.mkdir(exist_ok=True)
    for s, ii in idx.items():
        np.save(SPLITS / f"{s}_idx.npy", ii)
    (SPLITS / "split_kind.txt").write_text(kind + "\n")
    assert len(set(idx["train"]) | set(idx["val"]) | set(idx["test"])) == len(X), "split is not a partition"
    assert sum(len(v) for v in idx.values()) == len(X), "split has repeated rows"
    g = pd.MultiIndex.from_frame(X).factorize()[0]
    gs = {s: set(g[ii]) for s, ii in idx.items()}
    print(f"split kind: {kind} | distinct feature profiles: {g.max() + 1} | profiles shared train/val "
          f"{len(gs['train'] & gs['val'])}, train/test {len(gs['train'] & gs['test'])}, val/test {len(gs['val'] & gs['test'])}")
    lab = pd.Series(y3).groupby(g).nunique()
    print(f"profiles with >1 Diabetes_012 label (conflicting): {int((lab > 1).sum())}; rows in them: {int(np.isin(g, lab.index[lab > 1]).sum())}")
    print("rows:", len(X), "| duplicate feature+label rows:",
          int(pd.concat([X, pd.Series(y3, name="y")], axis=1).duplicated().sum()))
    print("3-class totals:", np.bincount(y3))
    print("prediabetes rows labeled 0 in UCI binary:", int(((y3 == 1) & (y.to_numpy() == 0)).sum()))
    for s, ii in idx.items():
        print(f"{s:5s} n={len(ii):6d}  3-class counts {np.bincount(y3[ii], minlength=3)}  binary positive %={100 * y.iloc[ii].mean():.3f}")
    if kind == "random":
        print("expected (notebooks): train 177576, val 38052, test 38052")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--kind", default="random", choices=["random", "group"])
    a = ap.parse_args()
    if a.make_split:
        _summary(a.kind)
