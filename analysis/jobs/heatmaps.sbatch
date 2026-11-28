#!/bin/bash
#SBATCH --job-name=a3_ig
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Integrated-Gradients heatmaps (analysis/heatmaps.py); queued 11/27 with --dependency=afterany:<post job>.
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for lab in 3class binary; do
  echo "### heatmaps $lab"
  python -m analysis.heatmaps --label $lab || echo "FAILED: heatmaps $lab"
done
echo "IG DONE"
