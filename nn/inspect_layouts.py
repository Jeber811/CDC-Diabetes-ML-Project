"""Write layout diagnostics for review (fit on TRAIN only):
  nn/results/deepinsight_overlap.csv   Medeiros-style overlap check (method x image size)
  nn/results/layouts.txt               feature grid for hand / igtd / deepinsight / random:0
Run: python -m nn.inspect_layouts
"""
import csv

from common.data import load_split
from nn.layouts import deepinsight_overlap_table, make_layout
from nn.train import ROOT

OUT = ROOT / "nn" / "results"


def main():
    d = load_split("binary")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = deepinsight_overlap_table(d["X_train"])
    with open(OUT / "deepinsight_overlap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    best = min((r for r in rows if r["overlapped_features_pct"] == 0), key=lambda r: (r["pixels"], r["method"] != "tsne"), default=None)
    print("smallest zero-overlap DeepInsight:", best)
    specs = ["hand", "risk", "igtd", "anti", "random:0"] + ([f"deepinsight:{best['method']}:{best['pixels']}"] if best else [])
    with open(OUT / "layouts.txt", "w") as fh:
        for s in specs:
            lay = make_layout(s, d["X_train"])
            fh.write(f"== {lay.name}  ({lay.H}x{lay.W}, overlapped features: {lay.n_overlapped_features()}) {lay.info}\n")
            for row in lay.grid_names():
                fh.write(" | ".join(f"{c or '.':>20s}" for c in row) + "\n")
            fh.write("\n")
    print((OUT / "layouts.txt").read_text())


if __name__ == "__main__":
    main()
