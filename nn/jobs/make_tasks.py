"""Write the sweep task file: one line per Slurm array task, commands separated by ' ; '.

    python nn/jobs/make_tasks.py --deepinsight deepinsight:tsne:7 --labels 3class binary > nn/jobs/tasks_main.txt
    sbatch --qos=short --array=1-$(wc -l < nn/jobs/tasks_main.txt)%12 \
        --export=ALL,TASKS=$PWD/nn/jobs/tasks_main.txt nn/jobs/sweep.sbatch
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--deepinsight", default="deepinsight:tsne:7")
ap.add_argument("--labels", nargs="+", default=["3class", "binary"])
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--n-random", type=int, default=20)
ap.add_argument("--per-task", type=int, default=4, help="runs per array task (amortizes env start-up)")
a = ap.parse_args()

runs = []
for lab in a.labels:
    T = f"python -m nn.train --label {lab}"
    for s in range(a.seeds):
        runs += [f"{T} --input raw --model mlp --seed {s}",
                 f"{T} --input raw --model xgb --seed {s}"]
        runs += [f"{T} --input {lay} --model cnn_small --seed {s}" for lay in ("hand", "risk", "igtd", "anti", a.deepinsight)]
    runs += [f"{T} --input random:{r} --model cnn_small --seed 0" for r in range(a.n_random)]
    runs += [f"{T} --input {a.deepinsight} --model cnn_medeiros --seed {s}" for s in range(3)]
nctd = [f"python -m nn.train --label {lab} --input nctd --model cnn_wang --seed {s}" for lab in a.labels for s in range(3)]

# Slow NCTD runs get their own tasks; the rest are packed per_task to a line.
for r in nctd:
    print(r)
for i in range(0, len(runs), a.per_task):
    print(" ; ".join(runs[i:i + a.per_task]))
