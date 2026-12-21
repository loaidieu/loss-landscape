"""Figures of the progress report (progress_report/), sized for the 5.5 inch text width.

They are drawn from saved results in results/ and runs/*/log.csv, nothing is recomputed.
We already handed in the progress report, so run_all.sh only redraws these in its
"progress" stage.

    fig_interp.pdf       1-D interpolations (init -> final for both models, seed 0 -> seed 1)
    fig_slices.pdf       train / validation slices around the final MLP and transformer
    fig_norm_scale.pdf   four normalizations (top row) and four plot settings (bottom row)
    fig_traj.pdf         MLP training path: PCA plane, random plane, residual, contour vs true loss
    fig_budget.pdf       batch-4096 epoch budget

    python3 -m scripts.report.progress_figures          # writes progress_report/figures/
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from landscape import plotting as PL
from landscape import runs
from landscape.paths import PROJECT_ROOT, RESULTS_DIR, RUNS_DIR
from landscape.results import load_result
from scripts.report.assets.figures import STYLE, draw_budget

WIDTH = 5.5  # text width in inches


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="progress_report/figures", help="folder (relative to the project root)")
    return parser.parse_args()


def load(rel):
    return load_result(RESULTS_DIR / rel)[1]


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def unit_ticks(ax, lim=1):
    ax.set_xticks([-lim, 0, lim])
    ax.set_yticks([-lim, 0, lim])


def interpolation_figure():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.45))
    panels = [("mnist/E1_init_to_final/interp.npz", "(a) MLP: init → final", "init", "final"),
              ("transformer/E1_init_to_final/interp.npz", "(b) Transformer: init → final", "init", "final"),
              ("mnist/X1_seed0_seed1/interp.npz", "(c) MLP: seed 0 → seed 1", "seed 0", "seed 1")]
    for axx, (rel, title, label_a, label_b) in zip(ax, panels):
        z = load(rel)
        axx.plot(z["alphas"], z["train_loss"], color=PL.BLUE, label="train")
        axx.plot(z["alphas"], z["val_loss"], color=PL.ORANGE, ls="--", label="validation")
        for v in [0, 1]:
            axx.axvline(v, color=PL.INK2, lw=0.6, ls=":")
        # the MLP losses cover 3 decades, the transformer's only go from 1.2 to 4.5
        if "transformer" not in rel:
            axx.set_yscale("log")
        axx.set_title(title)
        axx.set_xlabel(f"α   (0 = {label_a}, 1 = {label_b})")
    ax[0].set_ylabel("loss")
    ax[1].set_ylim(bottom=0)
    ax[0].legend(loc="upper right")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    return fig


def slices_figure():
    tfm_grids = sorted((RESULTS_DIR / "transformer/E2_slices").glob("slice_ckpt3000_filter_s0_r1.0_n*.npz"))
    models = [("mnist/E2_slices/slice_ckpt30_filter_s0_r1.0_n31.npz", "MLP"),
              (tfm_grids[-1].relative_to(RESULTS_DIR), "Transf.")]
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.6))
    for k, (rel, name) in enumerate(models):
        g = load(rel)
        xs = np.linspace(-1, 1, g["train_loss"].shape[0])
        # the train and the val panel of a model share their levels
        both = np.concatenate([g["train_loss"].ravel(), g["val_loss"].ravel()])
        levels = np.geomspace(both.min(), 2 * np.median(both), 14)
        for c, key in enumerate(["train_loss", "val_loss"]):
            panel = 2 * k + c
            axx, Z = ax[panel], g[key]
            PL.contour(axx, xs, xs, Z, levels=levels, log=True, label_every=0, xlabel="α",
                       ylabel="β" if panel == 0 else "")
            i, j = np.unravel_index(np.argmin(Z), Z.shape)  # lowest grid point
            axx.plot(xs[j], xs[i], "o", mfc="none", mec=PL.ORANGE, ms=5, mew=1.1, zorder=6)
            unit_ticks(axx)
            axx.set_title(f"({'abcd'[panel]}) {name}, {'train' if c == 0 else 'val.'}")
    fig.tight_layout(pad=0.3, w_pad=0.5)
    return fig


def normalization_and_scale_figure():
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH, 2.6))
    grids = {}
    for norm in ["none", "global", "layer", "filter"]:
        grids[norm] = load(f"mnist/E3_normalization/grid_{norm}_r1.0_n31.npz")["train_loss"]
    x_wide = np.linspace(-1, 1, 31)
    x_zoom = np.linspace(-0.2, 0.2, 31)

    # top row: the same levels everywhere, only the normalization changes
    levels = np.geomspace(min(Z.min() for Z in grids.values()), 1.0, 12)
    for k, (norm, Z) in enumerate(grids.items()):
        PL.contour(ax[0, k], x_wide, x_wide, Z, levels=levels, log=True, label_every=0, xlabel="α",
                   ylabel="β" if k == 0 else "")
        ax[0, k].set_title(f"({'abcd'[k]}) {norm}")

    # bottom row: the filter-normalized plane with different plot settings
    wide = grids["filter"]
    zoom = load("mnist/E3_normalization/grid_filter_r0.2_n31.npz")["train_loss"]
    clip = float(np.quantile(wide, 0.3))
    PL.contour(ax[1, 0], x_wide, x_wide, wide, levels=12, log=False, label_every=0, xlabel="α", ylabel="β")
    PL.contour(ax[1, 1], x_wide, x_wide, wide, levels=12, log=True, label_every=0, xlabel="α", ylabel="")
    PL.contour(ax[1, 2], x_wide, x_wide, wide, levels=np.linspace(wide.min(), clip, 10), filled=True, xlabel="α",
               ylabel="")
    PL.contour(ax[1, 3], x_zoom, x_zoom, zoom, levels=12, log=False, label_every=0, xlabel="α", ylabel="")
    titles = ["(e) ±1, linear levels", "(f) ±1, log levels", "(g) ±1, colors clipped", "(h) ±0.2, linear levels"]
    for axx, title in zip(ax[1], titles):
        axx.set_title(title)

    for axx in ax.ravel()[:7]:
        unit_ticks(axx)
    unit_ticks(ax[1, 3], 0.2)
    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=1.3)
    return fig


def trajectory_figure():
    tr = load("mnist/E4_trajectory_sb_wd/trajectory.npz")
    grid = load("mnist/E4_trajectory_sb_wd/pca_grid_n31.npz")
    log = runs.read_log(RUNS_DIR / "mnist_mlp_sb_wd")
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.55))

    Z, xs, ys = grid["train_loss"], grid["xs"], grid["ys"]
    PL.contour(ax[0], xs, ys, Z, levels=np.geomspace(Z.min(), np.quantile(Z, 0.95), 12), log=True, label_every=0,
               center=False, xlabel=f"PC1 ({100 * tr['evr'][0]:.0f}%)", ylabel=f"PC2 ({100 * tr['evr'][1]:.0f}%)")
    ax[0].set_aspect("auto")
    PL.trajectory(ax[0], tr["xy|PCA"])
    ax[0].set_title("(a) PCA plane")

    PL.trajectory(ax[1], 1e3 * tr["xy|random (filter-norm.)"])
    ax[1].set_title("(b) random plane")
    ax[1].set_xlabel("direction 1 (×10⁻³)")
    ax[1].set_ylabel("direction 2 (×10⁻³)")

    for key, color, label in [("PCA", PL.BLUE, "PCA"), ("random (filter-norm.)", PL.ORANGE, "random")]:
        ax[2].plot(tr["idxs"][:-1], tr["rel|" + key][:-1], color=color, label=label)
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("epoch")
    ax[2].set_ylabel("part outside plane")
    ax[2].set_title("(c) residual")
    ax[2].legend(loc="lower right", fontsize=6)

    ax[3].plot(log["epoch"], log["train_loss"], color=PL.BLUE, label="true loss")
    ax[3].plot(tr["idxs"], tr["surf_train"], color=PL.BLUE, ls="--", label="contour value")
    ax[3].set_yscale("log")
    ax[3].set_xlabel("epoch")
    ax[3].set_ylabel("train loss")
    ax[3].set_title("(d) loss vs. picture")
    ax[3].legend(fontsize=6)

    fig.tight_layout(pad=0.3, w_pad=0.4)
    return fig


def main():
    out = PROJECT_ROOT / parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    save(interpolation_figure(), out, "fig_interp")
    save(slices_figure(), out, "fig_slices")
    save(normalization_and_scale_figure(), out, "fig_norm_scale")
    save(trajectory_figure(), out, "fig_traj")
    save(draw_budget(load("mnist/E5b_lb_budget/budget.npz")), out, "fig_budget")


if __name__ == "__main__":
    main()
