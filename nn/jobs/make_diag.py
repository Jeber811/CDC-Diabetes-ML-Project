"""Diagnostic sweep (11/21): is early stopping too early, and is the XGBoost reference under-trained?

    python nn/jobs/make_diag.py > nn/jobs/tasks_diag.txt

Compare variants on VALIDATION metrics only (val macro-F1 after the val-tuned rule, val AUROC); test is reported but
must not drive the choice. Baseline = the existing main-sweep runs (es=macro_f1, patience 5, 30 epochs), seeds 0-2.
"""
NN_VARIANTS = {                      # tag -> extra args (all with 60 epochs)
    "diag_f1_p10": "--es-metric macro_f1 --patience 10",
    "diag_tf1_p10": "--es-metric tuned_f1 --patience 10",
    "diag_loss_p10": "--es-metric loss --patience 10",
    "diag_auc_p10": "--es-metric auroc --patience 10",
    "diag_loss_p10_lr3e-4": "--es-metric loss --patience 10 --lr 3e-4",
}
NN_CONFIGS = [("raw", "mlp"), ("hand", "cnn_small"), ("deepinsight:tsne:7", "cnn_small")]
XGB_VARIANTS = {
    "diag_xgb_lr0.1": "--xgb-lr 0.1 --xgb-trees 6000",
    "diag_xgb_t10k": "--xgb-lr 0.05 --xgb-trees 10000",
    "diag_xgb_lr0.1_cwnone": "--xgb-lr 0.1 --xgb-trees 6000 --class-weight none",
}
P = "python -m nn.train"
print("python -m nn.diag_duplicates")
xgb = [f"{P} --label {lab} --input raw --model xgb --seed {s} {args} --tag {tag}"
       for tag, args in XGB_VARIANTS.items() for lab in ("3class", "binary") for s in range(3)]
for i in range(0, len(xgb), 2):
    print(" ; ".join(xgb[i:i + 2]))
nn = [f"{P} --label {lab} --input {inp} --model {mod} --seed {s} --epochs 60 {args} --tag {tag}"
      for tag, args in NN_VARIANTS.items() for lab in ("3class", "binary") for inp, mod in NN_CONFIGS for s in range(3)]
for i in range(0, len(nn), 4):
    print(" ; ".join(nn[i:i + 4]))
