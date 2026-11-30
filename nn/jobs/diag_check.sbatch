#!/bin/bash
#SBATCH --job-name=a3_dchk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Gates the diagnostic array (afterok): new --es-metric options and XGBoost size flags.
set -euo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
S="--subsample 0.1 --epochs 3 --tag smoke"
for es in tuned_f1 loss auroc; do
  python -m nn.train --label 3class --input hand --model cnn_small --es-metric $es --patience 10 $S
done
python -m nn.train --label binary --input raw --model mlp --es-metric loss $S
python -m nn.train --label 3class --input raw --model xgb --xgb-lr 0.1 --xgb-trees 50 --xgb-depth 4 --class-weight none $S
python - <<'PY'
import json, glob
for p in ["runs/3class__hand__cnn_small__s0__smoke/metrics.json", "runs/binary__raw__mlp__s0__smoke/metrics.json"]:
    e = json.load(open(p))["extra"]
    if "history" in e:
        h = e["history"][-1]
        assert {"val_loss", "val_auroc"} <= set(h), p
        print(p, e["es_metric"], "best_epoch", e["best_epoch"], "val_loss %.4f" % h["val_loss"])
PY
echo "DIAG CHECK PASSED"
