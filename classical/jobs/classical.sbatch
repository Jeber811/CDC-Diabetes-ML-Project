#!/bin/bash
#SBATCH --job-name=a3_classical
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# One "label model [extra run_classical args]" per line of $TASKS (default classical/jobs/tasks_classical.txt).
# Submit from the repo root:
#   sbatch --array=1-$(wc -l < classical/jobs/tasks_classical.txt) classical/jobs/classical.sbatch
#   TASKS=classical/jobs/tasks_new.txt sbatch --export=ALL --array=1-N classical/jobs/classical.sbatch
set -eo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
TASKS=${TASKS:-classical/jobs/tasks_classical.txt}
read -r label model rest < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
echo "### classical.run_classical --label $label --model $model $rest  (split: $(cat splits/split_kind.txt 2>/dev/null || echo random))"
python -m classical.run_classical --label "$label" --model "$model" $rest --n-jobs "$SLURM_CPUS_PER_TASK" || { echo "FAILED: $label $model $rest"; exit 1; }
