#!/bin/bash
#SBATCH --job-name=a3_igtdchk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Exits non-zero if the IGTD/anti layouts or the layout printout still fail (gates the sweep via afterok).
set -euo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
python -m nn.inspect_layouts
for lay in igtd anti; do
  python -m nn.train --input $lay --model cnn_small --label binary --subsample 0.1 --epochs 3 --tag smoke
done
python -m nn.train --input igtd --model cnn_small --label 3class --subsample 0.1 --epochs 3 --tag smoke
echo "IGTD CHECK PASSED"
