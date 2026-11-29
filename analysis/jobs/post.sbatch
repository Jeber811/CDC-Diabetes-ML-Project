#!/bin/bash
#SBATCH --job-name=a3_post
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Batch 3, queued 11/27 with --dependency=afterany:<rerun array>:<classical array>.
# Order matters: ensembles first (they become runs), then significance + summary (which include the ensembles).
# STEPS="data" runs only the data analysis (no dependency needed). Each step logs FAILED and the next still runs.
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
touch analysis/__init__.py
run() { echo "### $*"; "$@" || echo "FAILED: $*"; }
if [ "${STEPS:-all}" = "data" ]; then
  run python -m analysis.data_stats
  exit 0
fi
echo "split: $(cat splits/split_kind.txt 2>/dev/null || echo random)"
[ -n "${DATA_STATS:-}" ] && run python -m analysis.data_stats
echo "rows per label (tag '' = main):"; for f in results/results_*.csv nn/results/results_*.csv; do [ -f "$f" ] && echo "$f $(($(wc -l < $f) - 1))"; done
for lab in 3class binary; do
  run python -m analysis.ensembles --label $lab
done
for lab in 3class binary binary_wang; do
  run python -m analysis.significance --label $lab
  run python -m analysis.summarize --label $lab
done
run python -m nn.diag_duplicates
if [ -z "${NO_HEATMAPS:-}" ]; then   # 11/29: NO_HEATMAPS=1 when only classical models changed (IG uses the NN runs)
  for lab in 3class binary; do
    run python -m analysis.heatmaps --label $lab
  done
fi
echo "POST DONE"
