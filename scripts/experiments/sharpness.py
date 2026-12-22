"""E5: small vs large batch, with and without weight decay (paper Fig. 2 vs Fig. 3).

For each final model: weight norm, train/val loss and accuracy, and the mean curvature
d^T H d over K random directions, raw ("none") and filter-normalized. The paper says
that raw sharpness just follows the weight norm (so the order "flips" with weight decay),
and that filter-normalized sharpness follows generalization.
Saves results/<tag>/sharpness.npz and sharpness.png/.pdf.

    python3 -m scripts.experiments.sharpness --runs runs/mnist_mlp_sb_wd runs/mnist_mlp_lb_wd_e960 \\
        --labels "bs64 wd" "bs4096 wd, 960 ep" --tag mnist/E5_sharpness
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from landscape import hessian
from landscape import plotting as PL
from landscape import runs
from landscape.results import results_dir, save_result
from landscape.sharpness import sharpness_summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True, help="one per run; 'wd' / 'no-wd' sets the color")
    parser.add_argument("--k", type=int, default=10, help="random directions per model")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    args = parser.parse_args()
    if len(args.runs) != len(args.labels):
        parser.error("give one label per run")
    return args


def plot(rows, k, out):
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.8))
    x = np.arange(len(rows))
    colors = [PL.BLUE if "wd" in r["label"] and "no" not in r["label"] else PL.ORANGE for r in rows]
    panels = [("k_none", "raw directions: κ = dᵀHd"), ("k_filter", "filter-normalized: κ = dᵀHd"),
              ("train_loss", "training loss (log scale)"), ("val_loss", "validation loss")]
    for ax, (key, title) in zip(axes, panels):
        values = [r[key] for r in rows]
        if key == "train_loss":
            # this spans two decades, so dots on a log axis (bars would be misleading)
            ax.set_yscale("log")
            ax.scatter(x, values, c=colors, s=28, zorder=3)
            ax.set_xlim(-0.6, len(rows) - 0.4)
        else:
            err = None
            if key.startswith("k_"):
                err = [r[key + "_sd"] / np.sqrt(k) for r in rows]  # standard error
            ax.bar(x, values, yerr=err, color=colors, width=0.6, capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(x, [r["label"] for r in rows], rotation=20, ha="right", fontsize=7)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    fig.suptitle(f"Final models; κ = mean over {k} random directions (± s.e.).  "
                 "blue = weight decay, orange = none", fontsize=8.5, y=1.04)
    fig.tight_layout()
    PL.save(fig, out / "sharpness")


def main():
    args = parse_args()
    rows = []
    for run, label in zip(args.runs, args.labels):
        r = sharpness_summary(run, k=args.k)
        row = dict(label=label, epochs=runs.read_config(run)["epochs"], steps=int(runs.read_log(run)["iter"][-1]))
        row.update(r)
        rows.append(row)
        print(f"{label:24s} |w|={r['wnorm']:6.2f}  val_loss={r['val_loss']:.4f} "
              f"val_acc={100 * r['val_acc']:.2f}%  train_loss={r['train_loss']:.4f}  "
              f"κ_none={r['k_none']:.4g}±{r['k_none_sd']:.2g}  "
              f"κ_filter={r['k_filter']:.4g}±{r['k_filter_sd']:.2g}")

    out = results_dir(args.tag)
    meta = dict(runs=args.runs, labels=args.labels, k=args.k, **hessian.method_meta())
    arrays = {key: np.array([r[key] for r in rows]) for key in rows[0] if key != "label"}
    save_result(out / "sharpness.npz", meta, **arrays)
    plot(rows, args.k, out)


if __name__ == "__main__":
    main()
