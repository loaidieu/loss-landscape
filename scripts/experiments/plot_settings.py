"""E3-C: one slice drawn six ways, to show how the plot settings change the picture.

A single filter-normalized random plane (seed 0), drawn with linear and log contour
levels, with clipped colors, zoomed in (±0.2 instead of ±1), and as a 3-D surface.
The data is the same in every panel. Saves the grids
results/<tag>/grid_filter_r{1.0,0.2}_n<n>.npz and partC_plotting_scale.png/.pdf.

    python3 -m scripts.experiments.plot_settings --ref runs/mnist_mlp_sb_wd --tag mnist/E3_normalization
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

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


def plot(label, Z_wide, Z_zoom, n, out):
    xs = np.linspace(-1, 1, n)
    xs_zoom = np.linspace(-0.2, 0.2, n)
    center = Z_wide[n // 2, n // 2]
    fig = plt.figure(figsize=(9.6, 6.0))

    ax = fig.add_subplot(2, 3, 1)
    PL.contour(ax, xs, xs, Z_wide, levels=15, log=False, label_every=3)
    ax.set_title("range ±1, 15 linear levels", fontsize=8)

    ax = fig.add_subplot(2, 3, 2)
    PL.contour(ax, xs, xs, Z_wide, levels=15, log=True, label_every=3)
    ax.set_title("range ±1, 15 log-spaced levels", fontsize=8)

    ax = fig.add_subplot(2, 3, 3)
    clip = float(np.quantile(Z_wide, 0.3))
    PL.contour(ax, xs, xs, Z_wide, levels=np.linspace(Z_wide.min(), clip, 12), filled=True, center=True)
    ax.set_title(f"range ±1, colour clipped at {clip:.2g}\n(30th percentile)", fontsize=8)

    ax = fig.add_subplot(2, 3, 4)
    PL.contour(ax, xs_zoom, xs_zoom, Z_zoom, levels=15, log=False, label_every=3)
    ax.set_title("range ±0.2, 15 linear levels", fontsize=8)

    PL.surface3d(fig, 235, xs, xs, Z_wide, title="3-D surface, range ±1")
    PL.surface3d(fig, 236, xs_zoom, xs_zoom, Z_zoom, title="3-D surface, range ±0.2")
    fig.suptitle(f"{label}: one filter-normalized random plane (train loss, centre {center:.3g}), drawn six ways",
                 fontsize=8.5)
    fig.tight_layout()
    PL.save(fig, out / "partC_plotting_scale")


def main():
    args = parse_args()
    cfg, params, run, idx = load_ref(args.ref)
    spec = tasks.spec(cfg, params)
    evaluate = tasks.eval_fn(cfg)
    out = results_dir(args.tag)
    wide = cached_random_plane(out, args.ref, params, spec, evaluate, "filter", 1.0, args.n)
    zoom = cached_random_plane(out, args.ref, params, spec, evaluate, "filter", 0.2, args.n)
    label = f"{run.name} ({checkpoint_label(cfg, idx, run)})"
    plot(label, wide["train_loss"], zoom["train_loss"], args.n, out)


if __name__ == "__main__":
    main()
