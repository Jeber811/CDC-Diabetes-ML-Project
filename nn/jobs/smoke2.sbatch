#!/bin/bash
#SBATCH --job-name=a3_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Re-check after the IGTD fix: layout printout + the IGTD-based runs (the others passed in smoke 412184).
set -uo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
python -m nn.inspect_layouts || echo "INSPECT FAILED"
S="--label binary --subsample 0.1 --epochs 3 --tag smoke"
for cfg in "igtd cnn_small" "anti cnn_small" "risk cnn_small" "raw xgb" "hand cnn_small" "random:1 cnn_small" "raw mlp" "deepinsight:tsne:7 cnn_small"; do
  set -- $cfg; echo "### $1 $2"
  python -m nn.train --input "$1" --model "$2" $S || echo "FAILED: $1 $2"
done
echo "### 3class checks"
python -m nn.train --input igtd --model cnn_small --label 3class --subsample 0.1 --epochs 3 --tag smoke || echo "FAILED 3class: igtd"
