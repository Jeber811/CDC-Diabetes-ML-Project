#!/bin/bash
#SBATCH --job-name=a3_v2chk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Gates the v2 rerun array (afterok), 11/27: group 3-class-stratified split + protocol v2
# (NN: --epochs 60 --es-metric tuned_f1 --patience 10; XGB: --xgb-lr 0.1 --xgb-trees 6000 --class-weight none).
# Exits non-zero on any failure, so the array then sits as DependencyNeverSatisfied.
set -euo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
python - <<'PY'
import numpy as np
from common.data import load_split
for lab in ("3class", "binary", "binary_wang"):
    d = load_split(lab)
    assert (len(d["y_train"]), len(d["y_val"]), len(d["y_test"])) == (177576, 38052, 38052), lab
    print(lab, "counts val", np.bincount(d["y_val"]), "test", np.bincount(d["y_test"]))
d = load_split("3class")
assert np.bincount(d["y_test"]).tolist() == [32055, 695, 5302], "test split != group notebooks (3-class stratified)"
print("SPLIT OK (matches group notebooks)")
PY
S="--subsample 0.1 --tag smoke_v2"
NN="--epochs 3 --es-metric tuned_f1 --patience 10"
python -m nn.train --label 3class --input raw --model mlp $NN $S
python -m nn.train --label 3class --input hand --model cnn_small $NN $S
python -m nn.train --label 3class --input igtd --model cnn_small $NN $S
python -m nn.train --label binary --input deepinsight:tsne:7 --model cnn_medeiros $NN $S
python -m nn.train --label binary_wang --input random:0 --model cnn_small $NN $S
python -m nn.train --label 3class --input nctd --model cnn_wang $NN $S
python -m nn.train --label 3class --input raw --model xgb --xgb-lr 0.1 --xgb-trees 50 --class-weight none $S
n=$(ls -d runs/*__smoke_v2 | wc -l)
[ "$n" -eq 7 ] || { echo "expected 7 smoke runs, got $n"; exit 1; }
echo "V2 RERUN CHECK PASSED"
