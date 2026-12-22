"""Plot helpers, so that every figure has the same style.

Colors: train is always blue, validation always orange. Loss values use a light-to-dark
blue colormap. Contour levels and color limits are always passed in explicitly, because
they change how the landscape looks (that is one of our experiments).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)  # filled contours
SEQ_LINES = LinearSegmentedColormap.from_list("seq_blue_lines", BLUE_RAMP[3:])  # lines (skip the palest)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.8, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
})


def save(fig, path):
    # saves path.png and path.pdf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def curves_1d(x, series, xlabel="α", title=None, mark=(0.0, 1.0), loss_ylim=None, figsize=(3.4, 3.6)):
    """Loss on top, accuracy below (shared x axis).

    series is a list of (label, color, linestyle, loss, acc); acc can be None.
    """
    has_acc = any(s[4] is not None for s in series)
    if has_acc:
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        axes = [ax]

    for label, color, ls, loss, acc in series:
        axes[0].plot(x, loss, color=color, ls=ls, label=label)
        if has_acc and acc is not None:
            axes[1].plot(x, 100 * np.asarray(acc), color=color, ls=ls)
    axes[0].set_ylabel("loss")
    if loss_ylim:
        axes[0].set_ylim(*loss_ylim)
    if has_acc:
        axes[1].set_ylabel("accuracy (%)")
    for ax in axes:
        for m in mark or ():
            ax.axvline(m, color=INK2, lw=0.6, ls=":")
    axes[-1].set_xlabel(xlabel)
    axes[0].legend(loc="best")
    if title:
        axes[0].set_title(title)
    fig.align_ylabels(axes)
    return fig, axes


def make_levels(Z, n, log, vmax=None):
    lo = float(np.nanmin(Z))
    hi = float(vmax if vmax is not None else np.nanmax(Z))
    if log:
        return np.geomspace(max(lo, 1e-6), hi, n)
    return np.linspace(lo, hi, n)


def level_label(v):
    return f"{v:.2g}" if abs(v) < 10 else f"{v:.0f}"


def contour(ax, alphas, betas, Z, levels=None, vmax=None, log=False, filled=False,
            label_every=2, center=True, xlabel="α (direction 1)", ylabel="β (direction 2)"):
    """Contour lines (or filled contours) of Z[i, j] = f(alphas[j], betas[i]).

    levels can be an array, a number of levels, or None (20 levels from min(Z) to
    vmax, which defaults to max(Z)). log=True spaces the levels logarithmically.
    """
    Z = np.asarray(Z)
    if levels is None:
        levels = make_levels(Z, 20, log, vmax)
    elif np.isscalar(levels):
        levels = make_levels(Z, int(levels), log, vmax)

    if log:
        color_norm = LogNorm(levels[0], levels[-1])
    else:
        color_norm = Normalize(levels[0], levels[-1])

    if filled:
        cs = ax.contourf(alphas, betas, np.clip(Z, None, levels[-1]), levels=levels, cmap=SEQ,
                         norm=color_norm, extend="neither")
        ax.contour(alphas, betas, Z, levels=levels, colors="white", linewidths=0.3, alpha=0.6)
    else:
        cs = ax.contour(alphas, betas, Z, levels=levels, cmap=SEQ_LINES, norm=color_norm, linewidths=0.9)
        if label_every:
            ax.clabel(cs, levels=cs.levels[::label_every], fontsize=6, fmt=level_label, inline=True)

    if center:
        ax.plot([0], [0], marker="+", color=INK, ms=7, mew=1.2, zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    return cs


def surface3d(fig, pos, alphas, betas, Z, vmax=None, title=None, elev=30, azim=-60):
    ax = fig.add_subplot(pos, projection="3d")
    A, B = np.meshgrid(alphas, betas)
    if vmax is not None:
        Z = np.clip(Z, None, vmax)
    ax.plot_surface(A, B, Z, cmap=SEQ, linewidth=0, antialiased=True, rcount=len(betas), ccount=len(alphas))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("α")
    ax.set_ylabel("β")
    ax.set_zlabel("loss")
    if title:
        ax.set_title(title)
    return ax


def trajectory(ax, xy, color=ORANGE, label=None, mark_every=None, annotate=None):
    """A projected training path. annotate is a list of (index, text) labels."""
    xy = np.asarray(xy)
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.4, label=label, zorder=4)
    ax.plot(xy[:, 0], xy[:, 1], "o", color=color, ms=2.8, mec="white", mew=0.5, zorder=4, markevery=mark_every)
    ax.plot(xy[0, 0], xy[0, 1], "o", color=color, ms=6, mec="white", mew=1.0, zorder=6)    # start
    ax.plot(xy[-1, 0], xy[-1, 1], "*", color=color, ms=9, mec="white", mew=0.6, zorder=6)  # end
    for i, text in annotate or ():
        ax.annotate(text, xy[i], textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
