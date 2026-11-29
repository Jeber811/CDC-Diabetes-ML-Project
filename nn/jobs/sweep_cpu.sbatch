#!/bin/bash
#SBATCH --job-name=a3_sweepcpu
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# CPU twin of nn/jobs/sweep.sbatch for the light models (MLP, XGBoost; XGBoost falls back from cuda to CPU),
# so the GPU queue only carries the CNNs. One line of $TASKS per array index; ' ; ' separates commands.
: ${TASKS:?set TASKS}
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
[ -n "$line" ] || { echo "no task ${SLURM_ARRAY_TASK_ID}"; exit 1; }
IFS=';' read -ra cmds <<< "$line"
for c in "${cmds[@]}"; do
  c=$(echo "$c" | xargs)
  echo "### $c"
  eval "$c" || echo "FAILED: $c"
done
