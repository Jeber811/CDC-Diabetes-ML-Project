#!/bin/bash
#SBATCH --job-name=a3_launch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Runs after the smoke job (afterany). If every smoke run succeeded, picks the DeepInsight size from the overlap check,
# writes nn/jobs/tasks_main.txt and submits the full sweep. Writes its decision to nn/results/SWEEP_STATUS.txt.
# Submit: sbatch --qos=short --dependency=afterany:<SMOKE_JOB> --export=ALL,SMOKE_JOB=<SMOKE_JOB> nn/jobs/launch_if_smoke_ok.sbatch
: ${SMOKE_JOB:?set SMOKE_JOB}
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
conda activate a3_env
cd "$SLURM_SUBMIT_DIR"
STATUS=nn/results/SWEEP_STATUS.txt
LOG=logs/a3_smoke_${SMOKE_JOB}.out
n_run=$(grep -c "^### " "$LOG" 2>/dev/null || echo 0)
n_fail=$(grep -c "FAILED" "$LOG" 2>/dev/null || echo 0)
DI=$(python - <<'EOF'
import csv
rows = list(csv.DictReader(open("nn/results/deepinsight_overlap.csv")))
ok = [r for r in rows if float(r["overlapped_features_pct"]) == 0]
pick = min((r for r in ok if r["method"] == "tsne"), key=lambda r: int(r["pixels"]), default=None) \
       or min(ok, key=lambda r: int(r["pixels"]), default=None)
print(f"deepinsight:{pick['method']}:{pick['pixels']}" if pick else "deepinsight:tsne:12")
EOF
)
{
  echo "smoke job $SMOKE_JOB: sections=$n_run failed=$n_fail  ($(date))"
  echo "DeepInsight choice: $DI"
} > "$STATUS"
if [ "$n_fail" -ne 0 ] || [ "$n_run" -lt 9 ]; then
  echo "NOT LAUNCHED: smoke test had failures or did not finish. Fix, then submit the sweep by hand (see make_tasks.py)." >> "$STATUS"
  exit 1
fi
python nn/jobs/make_tasks.py --deepinsight "$DI" --labels 3class binary > nn/jobs/tasks_main.txt
N=$(wc -l < nn/jobs/tasks_main.txt)
SW=$(sbatch --parsable --qos=short --array=1-${N}%12 --export=ALL,TASKS=$PWD/nn/jobs/tasks_main.txt nn/jobs/sweep.sbatch)
echo "LAUNCHED sweep job $SW with $N array tasks ($(grep -o 'python -m' nn/jobs/tasks_main.txt | wc -l) runs)" >> "$STATUS"
cat "$STATUS"
