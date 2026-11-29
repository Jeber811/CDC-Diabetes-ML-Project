#!/bin/bash
#SBATCH --job-name=a3_compare
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Random vs group-aware split (analysis/compare_splits.py). Submit from the RANDOM-split checkout after both posts.
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m analysis.compare_splits --group-root "${GROUP_ROOT:-$HOME/cap5610/a3_groupsplit}" || echo "FAILED: compare_splits"
echo "COMPARE DONE"
