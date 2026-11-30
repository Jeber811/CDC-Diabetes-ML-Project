#!/bin/bash
#SBATCH --job-name=a3_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# One line of $TASKS per array index; commands on a line are separated by ' ; ' and run in order.
# A failed command is logged ("FAILED: ...") and the next one still runs.
# Submit from the repo root (see nn/jobs/make_tasks.py).
: ${TASKS:?set TASKS}
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
[ -n "$line" ] || { echo "no task ${SLURM_ARRAY_TASK_ID}"; exit 1; }
IFS=';' read -ra cmds <<< "$line"
for c in "${cmds[@]}"; do
  c=$(echo "$c" | xargs)
  echo "### $c"
  eval "$c" || echo "FAILED: $c"
done
