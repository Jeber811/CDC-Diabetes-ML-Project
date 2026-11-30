#!/bin/bash
#SBATCH --job-name=a3_rchk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Checks the teammates' helper (common/report.py) end to end with a logistic regression; tag "check" keeps it out of tables.
set -eo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
python - <<'PY'
import time
from sklearn.linear_model import LogisticRegression
from common.data import load_split
from common.report import save_run
for label in ("3class", "binary"):
    d = load_split(label)
    t = time.time(); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(d["X_train"], d["y_train"]); fs = time.time() - t
    t = time.time(); pv, pt = clf.predict_proba(d["X_val"]), clf.predict_proba(d["X_test"]); ps = time.time() - t
    save_run(d, model="lr", seed=0, proba_val=pv, proba_test=pt, fit_seconds=fs, predict_seconds=ps,
             params=clf.get_params(), tag="check", class_weight="balanced")
PY
echo "REPORT CHECK PASSED"
