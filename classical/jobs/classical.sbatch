#!/bin/bash
#SBATCH --job-name=a3_classical
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# One "label model" pair per line of classical/jobs/tasks_classical.txt. Submit from the repo root:
#   sbatch --array=1-$(wc -l < classical/jobs/tasks_classical.txt) classical/jobs/classical.sbatch
set -eo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
read -r label model < <(sed -n "${SLURM_ARRAY_TASK_ID}p" classical/jobs/tasks_classical.txt)
echo "### classical.run_classical --label $label --model $model"
python -m classical.run_classical --label "$label" --model "$model" --n-jobs "$SLURM_CPUS_PER_TASK" || { echo "FAILED: $label $model"; exit 1; }
