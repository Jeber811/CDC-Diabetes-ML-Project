"""Extra comparisons on top of the main sweep (make_tasks.py). One line per Slurm array task.

    python nn/jobs/make_extras.py --deepinsight deepinsight:tsne:7 > nn/jobs/tasks_extra.txt

A. Wang-style binary label (prediabetes merged into positive): direct comparison with Wang et al. 2026.
B. Architecture vs representation: Wang's CNN on our layouts (hand, igtd, deepinsight), to compare against NCTD + Wang's CNN.
C. Class-imbalance handling ablation: class weights none / sqrt vs the default 'balanced' (MLP + hand CNN).
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--deepinsight", default="deepinsight:tsne:7")
ap.add_argument("--per-task", type=int, default=4)
a = ap.parse_args()

runs, slow = [], []
W = "python -m nn.train --label binary_wang"
for s in range(5):                                                   # A
    runs += [f"{W} --input raw --model mlp --seed {s}", f"{W} --input raw --model xgb --seed {s}"]
for s in range(3):
    runs += [f"{W} --input {lay} --model cnn_small --seed {s}" for lay in ("hand", "risk", "igtd", "anti", a.deepinsight)]
    slow += [f"{W} --input nctd --model cnn_wang --seed {s}"]
for lab in ("3class", "binary"):                                     # B
    for s in range(3):
        runs += [f"python -m nn.train --label {lab} --input {lay} --model cnn_wang --seed {s}"
                 for lay in ("hand", "igtd", a.deepinsight)]
for cw in ("none", "sqrt"):                                          # C
    for s in range(3):
        runs += [f"python -m nn.train --label 3class --input raw --model mlp --seed {s} --class-weight {cw} --tag cw_{cw}",
                 f"python -m nn.train --label 3class --input hand --model cnn_small --seed {s} --class-weight {cw} --tag cw_{cw}"]
for r in slow:
    print(r)
for i in range(0, len(runs), a.per_task):
    print(" ; ".join(runs[i:i + a.per_task]))
