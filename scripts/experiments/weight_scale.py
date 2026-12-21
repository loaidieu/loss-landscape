"""E1b: why does the training loss keep falling past alpha = 1 on the init -> final line?

Our guess: once almost every training image is classified correctly, bigger weights just
make the predictions more confident, which lowers the cross-entropy. To check it we
evaluate c * theta_final (all parameters times c) for a range of scales c.
Saves results/<tag>/scale.npz and scale.png/.pdf.

    python3 -m scripts.experiments.weight_scale --runs runs/mnist_mlp_sb_wd runs/mnist_mlp_sb_nowd \\
        --labels "batch 64, wd" "batch 64, no wd" --tag mnist/E1b_scale
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from landscape import params as P
from landscape import plotting as PL
from landscape import runs, tasks
from landscape.results import results_dir, save_result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=list(np.round(np.arange(0.5, 2.01, 0.05), 2)))
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    args = parser.parse_args()
    if len(args.runs) != len(args.labels):
        parser.error("give one label per run")
    return args


def loss_vs_scale(run, scales):
    evaluate = tasks.eval_fn(runs.read_config(run))
    theta = runs.load_checkpoint(run)
    rows = [evaluate(P.scale(theta, float(c))) for c in scales]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def plot(scales, labels, arrays, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for label, color in zip(labels, PL.SERIES):
        axes[0].plot(scales, arrays[label + "|train_loss"], color=color, label=label)
        axes[1].plot(scales, arrays[label + "|val_loss"], color=color, label=label)
    for ax, title in zip(axes, ["training loss", "validation loss"]):
        ax.axvline(1, color=PL.INK2, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("scale factor c   (loss of c · θ_final)")
        ax.set_title(title, fontsize=8.5)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    PL.save(fig, out / "scale")


def main():
    args = parse_args()
    scales = np.array(args.scales)
    arrays = {"scales": scales}
    for run, label in zip(args.runs, args.labels):
        for k, v in loss_vs_scale(run, scales).items():
            arrays[label + "|" + k] = v

        train = arrays[label + "|train_loss"]
        val = arrays[label + "|val_loss"]
        i1 = int(np.argmin(np.abs(scales - 1)))
        best = int(np.argmin(train))
        print(f"[{label}] train loss at c=1: {train[i1]:.5f}, lowest: {train[best]:.5f} at c={scales[best]:.2f}; "
              f"val loss at c=1: {val[i1]:.4f}, at that c: {val[best]:.4f}")

    out = results_dir(args.tag)
    save_result(out / "scale.npz", dict(runs=args.runs, labels=args.labels), **arrays)
    plot(scales, args.labels, arrays, out)


if __name__ == "__main__":
    main()
