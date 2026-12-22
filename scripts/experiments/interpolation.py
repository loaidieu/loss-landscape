"""E1: loss along the straight line between two networks.

    f(alpha) = L((1 - alpha) theta_A + alpha theta_B),  alpha from -0.5 to 1.5

We use it for init -> final, checkpoint -> final, small vs large batch (paper Fig. 2a, d)
and two seeds (extension X1). Saves results/<tag>/interp.npz and interp.png/.pdf.

    python3 -m scripts.experiments.interpolation --a runs/mnist_mlp_sb_wd@0 --b runs/mnist_mlp_sb_wd \\
        --label-a init --label-b final --tag mnist/E1_init_to_final
"""
import argparse

import numpy as np

from landscape import plotting as PL
from landscape import surfaces, tasks
from landscape.results import results_dir, save_result
from scripts.common import checkpoint_label, load_ref


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="network A, as run[@checkpoint]")
    parser.add_argument("--b", required=True, help="network B, as run[@checkpoint]")
    parser.add_argument("--label-a", default=None)
    parser.add_argument("--label-b", default=None)
    parser.add_argument("--range", type=float, nargs=2, default=[-0.5, 1.5])
    parser.add_argument("--n", type=int, default=41, help="number of points on the line")
    parser.add_argument("--ylim", type=float, nargs=2, default=None)
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_a, theta_a, run_a, idx_a = load_ref(args.a)
    cfg_b, theta_b, run_b, idx_b = load_ref(args.b)
    evaluate = tasks.eval_fn(cfg_a)  # both networks are evaluated on A's data
    alphas = np.linspace(args.range[0], args.range[1], args.n)
    r = surfaces.interpolate(evaluate, theta_a, theta_b, alphas)

    label_a = args.label_a or f"{run_a.name} ({checkpoint_label(cfg_a, idx_a, run_a)})"
    label_b = args.label_b or f"{run_b.name} ({checkpoint_label(cfg_b, idx_b, run_b)})"
    out = results_dir(args.tag)
    meta = dict(a=args.a, b=args.b, label_a=label_a, label_b=label_b)
    save_result(out / "interp.npz", meta, alphas=alphas, **r)

    series = [("train", PL.BLUE, "-", r["train_loss"], r["train_acc"]),
              ("validation", PL.ORANGE, "--", r["val_loss"], r["val_acc"])]
    fig, _ = PL.curves_1d(alphas, series, xlabel=f"α   (0 = {label_a},  1 = {label_b})", loss_ylim=args.ylim)
    PL.save(fig, out / "interp")

    i0 = np.argmin(np.abs(alphas))      # alpha = 0
    i1 = np.argmin(np.abs(alphas - 1))  # alpha = 1
    for split in ["train", "val"]:
        loss = r[split + "_loss"]
        print(f"[{args.tag}] {split}: L(0) = {loss[i0]:.4f}, L(1) = {loss[i1]:.4f}, "
              f"max on [0, 1] = {loss[i0:i1 + 1].max():.4f}")


if __name__ == "__main__":
    main()
