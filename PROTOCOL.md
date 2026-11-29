# Shared experiment protocol (everyone: data, classical ML, NN/CV)

Follow this so every model's numbers can go in one table, one significance test and one ensemble.

## 1. Data and split (identical rows for everyone)
- Load data **only** through `common.data.load_split(label)`. It applies the group split saved in `splits/{train,val,test}_idx.npy`. That split is the notebooks' split reproduced exactly (Chuck's notebook after the 11/23 Kaggle switch, and Liam's KNN notebook): 70/15/15, two `train_test_split` calls **stratified on `Diabetes_012`**, `random_state=42`. Sizes are 177,576 / 38,052 / 38,052; test = 32,055 / 695 / 5,302 (none / prediabetes / diabetes). Verified row-for-row on 11/27.
- Do **not** re-split, deduplicate, or resample val/test. The 23,899 exact duplicate rows (features + 3-class label) are kept, as the notebooks do.
- **Data file:** `diabetes_012_health_indicators_BRFSS2015.csv` in the repo root (committed by Chuck on 11/23). The loader checks that its rows match UCI #891 in the same order.

## 2. Labels
| `label=` | Classes | Use |
|---|---|---|
| `"3class"` | no diabetes / prediabetes / diabetes (`Diabetes_012`) | **main task** (group decision) |
| `"binary"` | diabetes vs rest (UCI `Diabetes_binary`; prediabetes counts as 0) | secondary task |
| `"binary_wang"` | (prediabetes + diabetes) vs none | optional; only for comparing with Wang et al. 2026 |
Run 3-class first. Run binary as well if time allows; it is cheap.

## 3. Preprocessing and class imbalance
- Fit every scaler, encoder or feature selector **on train only**.
  - `load_split` returns min-max-scaled `X_*` (fit on train) and unscaled `X_*_raw`.
  - Trees can use either. LR, SVM and k-NN should use the scaled arrays or their own train-fit scaler.
- Default imbalance handling is `class_weight="balanced"` (sklearn), or equivalent sample weights.
- Any oversampling (SMOTE etc.) is applied to **train only**. State what you used.

## 4. Model selection: validation only
- Tune hyperparameters on **val**, or by CV inside train. **Never look at test while choosing anything**: hyperparameters, features, thresholds or ensemble members.
- Evaluate test **once**, with the final configuration.
- Decision rule: report both the plain argmax prediction and the **val-tuned** rule. `save_run` does both: it fits per-class probability multipliers on val with `common.metrics.tune_class_scale` and applies them to test.

## 5. Metrics: one function for everyone
`common.metrics.evaluate` computes all metrics; `common.report.save_run` calls it for you.
- **Primary:** macro-F1.
- **Also:**
  - balanced accuracy
  - per-class precision, recall and F1 (prediabetes recall matters)
  - AUROC (binary, or macro one-vs-rest for 3-class)
  - PR-AUC
  - fit and predict seconds

## 6. Seeds
- **Stochastic models** (RF, boosting, MLP/CNN, anything with `random_state`): seeds 0, 1, 2 at minimum. Report mean ± sd.
- **Deterministic models** (LR with lbfgs, NB, k-NN): one run (`seed=0`).

## 7. Saving results (needed for ensembles and significance tests)
For every final model, call `common.report.save_run(...)` (example in its docstring). It writes:
- `runs/<label>__<input>__<model>__s<seed>/val_proba.npy` and `test_proba.npy`, each an `(n, K)` float32 array. Rows are in `load_split` order, columns in class order.
- `metrics.json`, with your hyperparameters in `params`.
- one row in `results/results_<label>.csv`.

Models without `predict_proba` (LinearSVC): wrap them in `CalibratedClassifierCV`, fit on train.

**Model names:** `lr`, `knn`, `nb`, `svm`, `cart`, `rf`, `xgb`, `lgbm`, `ensemble_<name>`.

`runs/` is git-ignored, so share each final model's `runs/<run_id>/` folder (two `.npy` files and `metrics.json`, about 0.5 MB) in the group drive, or force-add it with `git add -f runs/<run_id>`. Commit `results/results_<label>.csv` normally.

## 8. Ensembles
Ensembles are built from the saved **val** probabilities only:
- members are chosen on val
- stacking meta-models are fit on val, with cross-validation inside val
- weights are tuned on val

They are then scored once on test. This avoids the flaw in Wang 2026, which chose members using test results.

## 9. Group notebook models and the group-aware split (added 11/29)
- The notebook models (Liam: k-NN, MoG, ordinal LR; Michel: SVM) are re-implemented in `classical/run_classical.py` with the
  notebooks' preprocessing (`--input std7`: StandardScaler fit on train for BMI, MentHlth, PhysHlth, GenHlth, Age, Education,
  Income; binary columns kept 0/1; `common.data.notebook_features`) and the notebooks' grids, and saved with `save_run`.
  `--select argmax --tag check_nb` reproduces each notebook's own selection (k-NN 0.403, MoG 0.427, ordinal 0.421 test macro-F1).
- Chuck's group-aware split (`common.data.make_group_split`, copied from the EDA notebook) keeps identical 21-feature profiles in
  one partition (177,575 / 38,053 / 38,052; 0 shared profiles). It is a robustness check, not the main split: it lives in a
  separate checkout whose `splits/split_kind.txt` says `group` (`python -m common.data --make-split --kind group`), and
  `analysis/compare_splits.py` compares the two splits' summaries. `load_split()` returns `d["split"]`; `save_run` records it.
