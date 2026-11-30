#!/bin/bash
#SBATCH --job-name=a3_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Smoke test: every input type x model on 10% of train, binary label, 3 epochs. Tagged "smoke" in results.
# Submit from repo root:  sbatch --qos=short nn/jobs/smoke.sbatch
set -uo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
pip install -q astropy
cd "$SLURM_SUBMIT_DIR"
python -m nn.inspect_layouts || echo "INSPECT FAILED"
S="--label binary --subsample 0.1 --epochs 3 --tag smoke"
for cfg in "raw mlp" "raw xgb" "random:0 cnn_small" "hand cnn_small" "igtd cnn_small" \
           "deepinsight:tsne:7 cnn_small" "hand cnn_medeiros" "nctd cnn_wang"; do
  set -- $cfg
  echo "### $1 $2"
  python -m nn.train --input "$1" --model "$2" $S || echo "FAILED: $1 $2"
done
echo "### 3class checks"
for cfg in "raw xgb" "hand cnn_small"; do
  set -- $cfg
  python -m nn.train --input "$1" --model "$2" --label 3class --subsample 0.1 --epochs 3 --tag smoke || echo "FAILED 3class: $1 $2"
done
