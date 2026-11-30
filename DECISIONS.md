# Decisions log (feeds the report's Methods section)
Each entry: date, decision, one-line reason. Group-level decisions are marked [GROUP]; NN-specific ones [NN].

## Data
- 11/19 [GROUP] **Split:** reuse werbler's notebook split exactly. Two stratified `train_test_split` calls, `random_state=42`,
  70/15/15 (177,576 / 38,052 / 38,052), stratified on the UCI binary label. Row indices are saved in `splits/*.npy`.
  Everyone loads them via `common.data.load_split()`.
  Reason: identical rows for every model; the notebook split was already made.
- 11/19 [GROUP] **Duplicates kept** (~24k identical rows). Reason: survey answers are coarse, so identical rows are often different
  people. Wang et al. 2026 also kept them.
- 11/19 [NN] **Labels:**
  - Main task: 3-class (0 none, 1 prediabetes, 2 diabetes), from the Kaggle `diabetes_012` file. Its rows are checked to match UCI order.
  - Secondary task: binary.
  - The split stays stratified on binary, so prediabetes lands evenly by chance; per-split counts are reported.
  - Reason: 3-class was the plan emailed to the professor; binary allows comparison with prior work.
- 11/19 [NN] **Binary-label caveat:** the UCI `Diabetes_binary` class-0 count (218,334) equals none + prediabetes in the 3-class file
  (213,703 + 4,631). So prediabetes appears to be folded into class 0 ("diabetes vs not"), despite UCI's description.
  Wang et al. 2026's binary task instead merges prediabetes INTO the positive class (15.8% positive), so "binary" results are not
  directly comparable unless we also build that variant. To be confirmed with the Kaggle file.
- 11/19 [NN] **Scaling:** per-feature min-max to [0, 1], fit on TRAIN only (`load_split(scale="minmax")`). Raw codes stay available.

## Evaluation
- 11/19 [GROUP proposal] **Shared metrics** (`common/metrics.py`):
  - macro-F1 (primary), balanced accuracy, per-class precision/recall/F1, AUROC (macro one-vs-rest), PR-AUC,
    confusion matrix, fit/predict seconds.
  - Accuracy is secondary: predicting all-healthy already gets 84–86%.
- 11/19 [NN] **Decision rule:** argmax of probabilities. An optional per-class scale can be tuned on VALIDATION only
  (`tune_class_scale`), never on test.

## Compute
- 11/19 [NN] **Compute:** NN experiments run on the CRCV Slurm cluster, conda env `a3_env`.

## Layouts (LOCKED 11/19, before any results)
- 11/19 [NN] All layouts are 5×5 (21 features + 4 empty pixels = 0), so layouts differ only in arrangement.
  Data-driven layouts are fit on TRAIN rows only.
  - `random:0..19`: 20 random arrangements = the reference distribution.
  - `hand` (Jake): one clinical domain per row.
    Rows: cardiometabolic / general-physical-mental health (+ CholCheck as a health-engagement indicator) / lifestyle /
    access + socioeconomic / demographics.
  - `risk`: ADA risk-test items in the data (Age, Sex, HighBP, PhysActivity, BMI; Bang et al. 2009) plus HighChol,
    HeartDiseaseorAttack and PhysHlth fill the centre 3×3; GenHlth (self-rated health; Idler & Benyamini 1997) at the centre.
  - `igtd`: official IGTD functions, Pearson feature distance, Euclidean pixel distance, absolute error.
    max_step 1000, val_step 100, min_gain 1e-5, switch_t 0 (Medeiros et al. 2023 Table 4).
  - `anti`: IGTD with the pixel-distance ranking reversed, so the most similar features are placed farthest apart (control).
  - `deepinsight`: pyDeepInsight with t-SNE (perplexity 5, cosine) on a 20k-row train subsample.
    Image size = the smallest with 0 feature overlap (Medeiros et al. 2023's overlap check); see nn/results/deepinsight_overlap.csv.
  - `nctd` (value-drawing): N×N cyclic shifts tiled 2×2 → 42×42, as described by Wang et al. 2026; uses Wang's 4-block CNN.
- 11/19 [NN] Rule: every layout is reported (not only the best). Grid shape 3×7 is a low-priority optional ablation.
- 11/19 [NN] **Split check passed:** recreated split = 177,576 / 38,052 / 38,052, positive 13.933% (matches werbler's notebook).
  24,206 duplicate rows (kept).
- 11/19 [NN] **Binary-label finding CONFIRMED:** all 4,631 prediabetes rows (Kaggle Diabetes_012 = 1) have UCI Diabetes_binary = 0.
  UCI/werbler "binary" = diabetes vs (none + prediabetes). Wang et al. 2026's binary = (prediabetes + diabetes) vs none.
  Kaggle 012 rows match UCI rows/order exactly.
  3-class counts: train 149,618 / 3,216 / 24,742; val 32,038 / 712 / 5,302; test 32,047 / 703 / 5,302.
