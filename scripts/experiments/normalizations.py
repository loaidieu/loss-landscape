"""E3-B: the same random plane, drawn with each of the four normalizations.

One pair of raw random directions (seed 0), normalized four ways (none, global, layer,
filter), all plotted with the same log contour levels. Only the normalization changes.
Saves the grids results/<tag>/grid_<norm>_r1.0_n<n>.npz and partB_normalizations.png/.pdf.

    python3 -m scripts.experiments.normalizations --ref runs/mnist_mlp_sb_wd --tag mnist/E3_normalization
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from landscape import directions as D
from landscape import plotting as PL
from landscape import tasks
from landscape.results import results_dir
from scripts.common import checkpoint_label, load_ref
from scripts.experiments.shared import cached_random_plane


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="run[@checkpoint]")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    parser.add_argument("--n", type=int, default=31, help="grid points per axis")
    return parser.parse_args()


def plot(label, grids, xs, n, out):
    # levels from the center value of the filter-normalized plane up to 20x that
    center = grids["filter"]["train_loss"][n // 2, n // 2]
    levels = np.geomspace(max(center, 1e-4), 20 * max(center, 0.05), 16)
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9))
    for ax, norm in zip(axes, D.NORMALIZATIONS):
        Z = grids[norm]["train_loss"]
        PL.contour(ax, xs, xs, Z, levels=levels, log=True, label_every=4, ylabel="β" if norm == "none" else "")
        below_top = np.mean(Z <= levels[-1])
        ax.set_title(f"{norm}\nmax {Z.max():.3g} · {100 * below_top:.0f}% of grid below top level", fontsize=8)
    fig.suptitle(f"{label}: same seed, same contour levels ({levels[0]:.2g}–{levels[-1]:.2g}, log); "
                 f"only the normalization differs", fontsize=8, y=1.03)
    fig.tight_layout()
    PL.save(fig, out / "partB_normalizations")


def main():
    args = parse_args()
    cfg, params, run, idx = load_ref(args.ref)
    spec = tasks.spec(cfg, params)
    evaluate = tasks.eval_fn(cfg)
    out = results_dir(args.tag)

    grids = {}
    for norm in D.NORMALIZATIONS:
        grids[norm] = cached_random_plane(out, args.ref, params, spec, evaluate, norm, 1.0, args.n)

    label = f"{run.name} ({checkpoint_label(cfg, idx, run)})"
    plot(label, grids, np.linspace(-1, 1, args.n), args.n, out)


if __name__ == "__main__":
    main()
