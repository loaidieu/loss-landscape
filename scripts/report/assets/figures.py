"""Figures of the report, sized for the 5.5 inch text width of the NeurIPS template.

    fig_trajectory.pdf   transformer path on the PCA plane and on a random plane, and the residual
    fig_scale.pdf        one slice drawn four ways (linear / log levels, clipped colors, zoom)
    fig_budget.pdf       batch-4096 training budget vs the batch-64 run
"""
import matplotlib.pyplot as plt
import numpy as np

from landscape import plotting as PL
from landscape.paths import RESULTS_DIR

# smaller fonts than the experiment figures, since these are printed at text width
STYLE = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "lines.linewidth": 1.2}


def save(fig, assets, name):
    fig.savefig(assets.fig_dir / name)
    plt.close(fig)


def trajectory_figure(assets):
    _, tr = assets.load(f"{assets.tfm}/E4_trajectory/trajectory.npz")
    _, grid = assets.load(assets.latest(f"{assets.tfm}/E4_trajectory", "pca_grid_n*.npz"))
    if tr is None or grid is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.72))

    Z, xs, ys = grid["train_loss"], grid["xs"], grid["ys"]
    PL.contour(ax[0], xs, ys, Z, levels=np.geomspace(Z.min(), np.quantile(Z, 0.95), 12), log=True,
               label_every=0, center=False, xlabel=f"PC1 ({100 * tr['evr'][0]:.0f}%)",
               ylabel=f"PC2 ({100 * tr['evr'][1]:.0f}%)")
    ax[0].set_aspect("auto")
    PL.trajectory(ax[0], tr["xy|PCA"])
    ax[0].set_title("(a) PCA plane, train loss")

    PL.trajectory(ax[1], tr["xy|random (filter-norm.)"])
    ax[1].ticklabel_format(style="sci", scilimits=(-2, 2))
    ax[1].set_title("(b) random filter-norm. plane")
    ax[1].set_xlabel("direction 1")
    ax[1].set_ylabel("direction 2")

    curves = [("PCA", PL.BLUE, "PCA"), ("random (filter-norm.)", PL.ORANGE, "random"),
              ("init→final × random", PL.AQUA, "init→final × rand.")]
    for key, color, label in curves:
        ax[2].plot(tr["idxs"][:-1], tr["rel|" + key][:-1], color=color, label=label)
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("training step")
    ax[2].set_ylabel("rel. residual")
    ax[2].set_title("(c) part of path outside plane")
    ax[2].legend(loc="lower right", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="none",
                 handlelength=1.3)

    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, assets, "fig_trajectory.pdf")


def scale_figure(assets):
    # use the MLP's E3 grids if they exist, otherwise the transformer's
    has_mlp_grids = list((RESULTS_DIR / assets.mlp / "E3_normalization").glob("grid_filter_r0.2_n*.npz"))
    src = assets.mlp if has_mlp_grids else assets.tfm
    _, wide = assets.load(assets.latest(f"{src}/E3_normalization", "grid_filter_r1.0_n*.npz"))
    _, zoom = assets.load(assets.latest(f"{src}/E3_normalization", "grid_filter_r0.2_n*.npz"))

    if wide is not None:
        n = wide["train_loss"].shape[0]
        if src == "mnist":
            name = "the MNIST MLP"
        elif src == assets.tfm:
            name = "the transformer"
        else:
            name = f"the {src} MLP"
        assets.text("scaleSource", f"{name} (final checkpoint, ${n}\\times{n}$ grid)")
    else:
        assets.number("scaleSource", None)
    if wide is None or zoom is None:
        return

    Z1, Z2 = wide["train_loss"], zoom["train_loss"]
    x1 = np.linspace(-1, 1, Z1.shape[0])
    x2 = np.linspace(-0.2, 0.2, Z2.shape[0])
    clip = float(np.quantile(Z1, 0.3))
    fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.52))
    PL.contour(ax[0], x1, x1, Z1, levels=12, log=False, label_every=0, xlabel="α", ylabel="β")
    PL.contour(ax[1], x1, x1, Z1, levels=12, log=True, label_every=0, xlabel="α", ylabel="")
    PL.contour(ax[2], x1, x1, Z1, levels=np.linspace(Z1.min(), clip, 10), filled=True, xlabel="α", ylabel="")
    PL.contour(ax[3], x2, x2, Z2, levels=12, log=False, label_every=0, xlabel="α", ylabel="")
    titles = ["(a) ±1, linear levels", "(b) ±1, log levels", "(c) ±1, colour clipped", "(d) ±0.2, linear levels"]
    for axx, title in zip(ax, titles):
        axx.set_title(title, fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, assets, "fig_scale.pdf")


def draw_budget(zb):
    """Training loss and raw / filter-normalized curvature against the batch-4096 epoch budget.
    The progress report uses this too."""
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.75))
    for group, color in [("wd", PL.BLUE), ("no-wd", PL.ORANGE)]:
        epochs = zb[group + "|epochs"]
        m = int(zb[group + "|matched"])
        for axx, key in zip(ax, ["train_loss", "k_none", "k_filter"]):
            values = zb[group + "|" + key]
            axx.plot(epochs, values, "o-", color=color, ms=2.5, label=f"bs 4096, {group}")
            axx.plot(epochs[m], values[m], "*", color=color, ms=8, mec="white", mew=0.5, zorder=5)
            axx.axhline(float(zb[group + "|sb_" + key]), color=color, ls="--", lw=0.9, label=f"bs 64, {group}")

    ticks = sorted(set(np.concatenate([zb["wd|epochs"], zb["no-wd|epochs"]]).tolist()))
    titles = ["(a) training loss", r"(b) $\kappa$, raw directions", r"(c) $\kappa$, filter-normalized"]
    for axx, title in zip(ax, titles):
        axx.set_xscale("log", base=2)
        axx.set_yscale("log")
        axx.set_xticks(ticks, [str(e) for e in ticks], fontsize=5.5, rotation=60)
        axx.minorticks_off()
        axx.set_xlabel("batch-4096 epochs")
        axx.set_title(title)
    ax[0].legend(fontsize=5.3, handlelength=1.4, frameon=True, framealpha=0.95, edgecolor="none")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    return fig


def budget_figure(assets):
    _, zb = assets.load(f"{assets.mlp}/E5b_lb_budget/budget.npz", need_current_curvature=True)
    if zb is not None:
        save(draw_budget(zb), assets, "fig_budget.pdf")
