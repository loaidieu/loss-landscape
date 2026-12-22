"""E2b: training vs validation loss around checkpoints, over K random directions.

E2 only looks at one random plane, so "the validation minimum is off-center" is a single
sample. Here, for every checkpoint and K filter-normalized random directions d_k, we take
fine 1-D slices L(theta_c + alpha d_k) of the train and val loss, and the curvatures
d^T H_train d and d^T H_val d at the checkpoint. Per checkpoint we report mean +- s.d.
over the K directions of
    |alpha*|  where the slice minimum is (0 = the checkpoint is the minimum)
    drop      how much lower that minimum is than L(0), in % of L(0)
    kappa     the curvature at the checkpoint

Saves results/<tag>/trainval.npz (cache, recomputed if the settings change),
summary.txt and trainval.png/.pdf.

    python3 -m scripts.experiments.train_vs_val --run runs/mnist_mlp_sb_wd --ckpts 1 5 15 30 \\
        --tag mnist/E2b_trainval
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landscape import directions as D
from landscape import hessian
from landscape import plotting as PL
from landscape import runs, surfaces, tasks
from landscape.results import load_meta, load_result, results_dir, save_result
from scripts.common import checkpoint_label


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpts", type=int, nargs="+", required=True)
    parser.add_argument("--k", type=int, default=5, help="random directions per checkpoint")
    parser.add_argument("--range", type=float, default=0.5)
    parser.add_argument("--n", type=int, default=41)
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    return parser.parse_args()


def compute(args, run, cfg, alphas):
    """For every checkpoint c: "train|c" and "val|c" are (K, n) slices,
    "ktrain|c" and "kval|c" are the K curvatures."""
    evaluate = tasks.eval_fn(cfg)
    grad_train = tasks.grad_fn(cfg, "train")
    grad_val = tasks.grad_fn(cfg, "val")
    res = {}
    for c in args.ckpts:
        params = runs.load_checkpoint(run, c)
        spec = tasks.spec(cfg, params)
        train, val, k_train, k_val = [], [], [], []
        for seed in range(args.k):
            d = D.random_directions(params, spec, seed=seed, n=1, norm="filter")[0]
            r = surfaces.slice_1d(evaluate, params, d, alphas)
            train.append(r["train_loss"])
            val.append(r["val_loss"])
            k_train.append(hessian.directional_curvature(grad_train, params, d))
            k_val.append(hessian.directional_curvature(grad_val, params, d))
        res[f"train|{c}"] = np.array(train)
        res[f"val|{c}"] = np.array(val)
        res[f"ktrain|{c}"] = np.array(k_train)
        res[f"kval|{c}"] = np.array(k_val)
        print(f"  checkpoint {c} done", flush=True)
    return res


def summary_lines(args, run, cfg, res, alphas):
    i0 = args.n // 2  # alpha = 0
    lines = []
    for c in args.ckpts:
        for split in ["train", "val"]:
            L = res[f"{split}|{c}"]
            alpha_min = np.abs(alphas[np.argmin(L, axis=1)])
            drop = 100 * (L[:, i0] - L.min(axis=1)) / L[:, i0]
            kappa = res[f"k{split}|{c}"]
            lines.append(f"{checkpoint_label(cfg, c, run):10s} {split:5s} L(0)={L[0, i0]:.4f}  "
                         f"|alpha*|={alpha_min.mean():.3f}±{alpha_min.std():.3f}  "
                         f"drop={drop.mean():.2f}±{drop.std():.2f}%  "
                         f"kappa={kappa.mean():.4g}±{kappa.std():.2g}")
    return lines


def plot(args, run, cfg, res, alphas, out):
    i0 = args.n // 2
    fig, axes = plt.subplots(1, len(args.ckpts), figsize=(2.4 * len(args.ckpts), 2.4))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, args.ckpts):
        for split, color, name in [("train", PL.BLUE, "train"), ("val", PL.ORANGE, "validation")]:
            for k, row in enumerate(res[f"{split}|{c}"]):
                ax.plot(alphas, row - row[i0], color=color, lw=1.0, alpha=0.8, label=name if k == 0 else None)
                j = np.argmin(row)
                ax.plot(alphas[j], row[j] - row[i0], "o", color=color, ms=3)  # slice minimum
        ax.axhline(0, color=PL.INK2, lw=0.6)
        ax.set_title(checkpoint_label(cfg, c, run), fontsize=8.5)
        ax.set_xlabel("α")
    axes[0].set_ylabel("L(α) − L(0)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{run.name}: {args.k} filter-normalized random directions per checkpoint (● = slice minimum)",
                 fontsize=8.5, y=1.03)
    fig.tight_layout()
    PL.save(fig, out / "trainval")


def main():
    args = parse_args()
    run = Path(args.run)
    cfg = runs.read_config(run)
    alphas = np.linspace(-args.range, args.range, args.n)
    out = results_dir(args.tag)

    # reuse the cache if it was made with the same settings
    cache = out / "trainval.npz"
    meta = load_meta(cache)
    if meta.get("ckpts") == args.ckpts and meta.get("k") == args.k and hessian.is_current(meta):
        res = load_result(cache)[1]
    else:
        res = compute(args, run, cfg, alphas)
        meta = dict(run=str(run), ckpts=args.ckpts, k=args.k, range=args.range, n=args.n, **hessian.method_meta())
        save_result(cache, meta, alphas=alphas, **res)

    lines = summary_lines(args, run, cfg, res, alphas)
    print("\n".join(lines))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    plot(args, run, cfg, res, alphas, out)


if __name__ == "__main__":
    main()
