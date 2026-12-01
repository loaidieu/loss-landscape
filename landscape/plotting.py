"""Figures: 1-D curves, 2-D contour / heat-map / surface plots, trajectories.

Design choices (kept consistent across every figure in the report):
  * identity colors: train = blue, validation = orange, third series = aqua;
  * magnitude (loss value) = a single-hue blue ramp, light -> dark;
  * no dual y-axes: loss and accuracy go in two stacked panels sharing x;
  * contour levels and color limits are explicit arguments, because they change
    the apparent shape of the landscape and must be reported.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
         "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", _RAMP)           # fills: 100 -> 700
SEQ_LINES = LinearSegmentedColormap.from_list("seq_blue_lines", _RAMP[3:])  # lines: >= 250


def setup():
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


setup()


def save(fig, path):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
def curves_1d(x, series, xlabel="α", title=None, mark=(0.0, 1.0), loss_ylim=None, figsize=(3.4, 3.6)):
    """``series``: list of (label, color, linestyle, loss_array, acc_array_or_None).
    Two stacked panels (loss on top, accuracy below), shared x."""
    has_acc = any(s[4] is not None for s in series)
    fig, axes = plt.subplots(2 if has_acc else 1, 1, figsize=figsize, sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]} if has_acc else None)
    axes = np.atleast_1d(axes)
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


def contour(ax, alphas, betas, Z, levels=None, vmax=None, log=False, filled=False,
            label_every=2, center=True, xlabel="α (direction 1)", ylabel="β (direction 2)"):
    """Contour lines (or filled bands) of ``Z[i, j] = f(alphas[j], betas[i])``.

    ``levels`` default: 20 linear levels from min(Z) to ``vmax`` (default max Z).
    ``log=True`` uses log-spaced levels; ``vmax`` clips the color range (values
    above it are not drawn as lines / are saturated in fills).
    """
    Z = np.asarray(Z)
    lo, hi = float(np.nanmin(Z)), float(vmax if vmax is not None else np.nanmax(Z))
    if levels is None:
        levels = np.geomspace(max(lo, 1e-6), hi, 20) if log else np.linspace(lo, hi, 20)
    elif np.isscalar(levels):
        levels = np.geomspace(max(lo, 1e-6), hi, int(levels)) if log else np.linspace(lo, hi, int(levels))
    nrm = LogNorm(levels[0], levels[-1]) if log else Normalize(levels[0], levels[-1])
    if filled:
        cs = ax.contourf(alphas, betas, np.clip(Z, None, levels[-1]), levels=levels, cmap=SEQ, norm=nrm,
                         extend="neither")
        ax.contour(alphas, betas, Z, levels=levels, colors="white", linewidths=0.3, alpha=0.6)
    else:
        cs = ax.contour(alphas, betas, Z, levels=levels, cmap=SEQ_LINES, norm=nrm, linewidths=0.9)
        if label_every:
            ax.clabel(cs, levels=cs.levels[::label_every], fontsize=6, fmt=_fmt, inline=True)
    if center:
        ax.plot([0], [0], marker="+", color=INK, ms=7, mew=1.2, zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    return cs


def _fmt(v):
    return f"{v:.2g}" if abs(v) < 10 else f"{v:.0f}"


def surface3d(fig, pos, alphas, betas, Z, vmax=None, title=None, elev=30, azim=-60):
    ax = fig.add_subplot(pos, projection="3d")
    A, B = np.meshgrid(alphas, betas)
    Zc = np.clip(Z, None, vmax) if vmax is not None else Z
    ax.plot_surface(A, B, Zc, cmap=SEQ, linewidth=0, antialiased=True, rcount=len(betas), ccount=len(alphas))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("α")
    ax.set_ylabel("β")
    ax.set_zlabel("loss")
    if title:
        ax.set_title(title)
    return ax


def trajectory(ax, xy, color=ORANGE, label=None, mark_every=None, annotate=None):
    """Projected path; ``annotate`` = list of (index, text) to label points."""
    xy = np.asarray(xy)
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.4, label=label, zorder=4)
    ax.plot(xy[:, 0], xy[:, 1], "o", color=color, ms=2.8, mec="white", mew=0.5, zorder=4,
            markevery=mark_every)
    ax.plot(xy[0, 0], xy[0, 1], "o", color=color, ms=6, mec="white", mew=1.0, zorder=6)
    ax.plot(xy[-1, 0], xy[-1, 1], "*", color=color, ms=9, mec="white", mew=0.6, zorder=6)
    for i, txt in annotate or ():
        ax.annotate(txt, xy[i], textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
