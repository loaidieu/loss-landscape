"""E2: 2-D slices of training and validation loss around a few checkpoints.

    f(alpha, beta) = L(theta_c + alpha d1 + beta d2),  alpha, beta in [-1, 1]

All checkpoints use the same random draws (same seed), each normalized to that
checkpoint's weights, and all panels use the same contour levels. The lowest grid point
of each panel gets a circle. For the validation loss it is often not at the center.

Saves one grid per checkpoint, results/<tag>/slice_ckpt<c>_<norm>_s<seed>_r<range>_n<n>.npz
(delete it to recompute), and the figure slices_<norm>_s<seed>.png/.pdf.

    python3 -m scripts.experiments.slices --run runs/mnist_mlp_sb_wd --ckpts 1 5 15 30 --tag mnist/E2_slices
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landscape import directions as D
from landscape import params as P
from landscape import plotting as PL
from landscape import runs, surfaces, tasks
from landscape.results import load_result, results_dir, save_result
from scripts.common import checkpoint_label


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpts", type=int, nargs="+", required=True, help="checkpoints (epochs or steps)")
    parser.add_argument("--norm", default="filter", choices=D.NORMALIZATIONS)
    parser.add_argument("--one-d", default="zero", choices=D.ONE_D_OPTIONS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the random directions")
    parser.add_argument("--range", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=31, help="grid points per axis")
    parser.add_argument("--vmax", type=float, default=None, help="top contour level (default: 2x the median)")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    return parser.parse_args()


def get_grid(args, run, evaluate, ckpt, xs, out):
    # the grid around one checkpoint, from the cache file if we already computed it
    cache = out / f"slice_ckpt{ckpt}_{args.norm}_s{args.seed}_r{args.range}_n{args.n}.npz"
    if cache.exists():
        return load_result(cache)[1]

    cfg = runs.read_config(run)
    params = runs.load_checkpoint(run, ckpt)
    spec = tasks.spec(cfg, params)
    d1, d2 = D.random_directions(params, spec, seed=args.seed, norm=args.norm, one_d=args.one_d)
    print(f"checkpoint {ckpt}: cos(d1, d2) = {P.cosine(d1, d2):+.4f}")
    grid = surfaces.slice_2d(evaluate, params, d1, d2, xs, xs)
    meta = dict(run=str(run), ckpt=ckpt, norm=args.norm, one_d=args.one_d, seed=args.seed)
    save_result(cache, meta, **grid)
    return grid


def plot(args, run, cfg, grids, xs, out):
    # one row per checkpoint (train | validation), the same log-spaced levels everywhere
    all_values = np.concatenate([grids[c][k].ravel() for c in args.ckpts for k in ["train_loss", "val_loss"]])
    lo = max(float(all_values.min()), 1e-4)
    hi = args.vmax or float(2 * np.median(all_values))
    levels = np.geomspace(lo, hi, 18)

    n_rows = len(args.ckpts)
    fig, axes = plt.subplots(n_rows, 2, figsize=(6.0, 2.7 * n_rows), squeeze=False)
    rows = []
    for r, c in enumerate(args.ckpts):
        for col, key in enumerate(["train_loss", "val_loss"]):
            ax = axes[r, col]
            Z = grids[c][key]
            PL.contour(ax, xs, xs, Z, levels=levels, log=True, label_every=3,
                       xlabel="α" if r == n_rows - 1 else "", ylabel="β" if col == 0 else "")
            # circle at the lowest grid point
            i, j = np.unravel_index(np.argmin(Z), Z.shape)
            ax.plot(xs[j], xs[i], "o", mfc="none", mec=PL.ORANGE, ms=6, mew=1.2, zorder=6)

            name = "train" if col == 0 else "validation"
            center = Z[args.n // 2, args.n // 2]
            ax.set_title(f"{name}, {checkpoint_label(cfg, c, run)}\ncentre {center:.3g} · "
                         f"min {Z.min():.3g} @ ({xs[j]:+.2f}, {xs[i]:+.2f})", fontsize=7.5)
            rows.append((c, name, center, Z.min(), xs[j], xs[i]))

    fig.suptitle(f"{run.name}: {args.norm}-normalized random plane (seed {args.seed}); "
                 f"shared log contour levels {lo:.2g}–{hi:.2g}; + = checkpoint, ○ = grid argmin",
                 fontsize=7.5, y=1.0)
    fig.tight_layout()
    PL.save(fig, out / f"slices_{args.norm}_s{args.seed}")
    return rows


def main():
    args = parse_args()
    run = Path(args.run)
    cfg = runs.read_config(run)
    evaluate = tasks.eval_fn(cfg)
    xs = np.linspace(-args.range, args.range, args.n)
    out = results_dir(args.tag)

    grids = {}
    for c in args.ckpts:
        grids[c] = get_grid(args, run, evaluate, c, xs, out)

    for c, name, center, zmin, x, y in plot(args, run, cfg, grids, xs, out):
        print(f"ckpt {c:4d} {name:10s} center {center:.4f}  min {zmin:.4f} at ({x:+.2f}, {y:+.2f})")


if __name__ == "__main__":
    main()
