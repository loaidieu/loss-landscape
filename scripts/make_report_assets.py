"""Build the report's figures (sized for the 5.5 in template text width) and its
LaTeX tables / number macros directly from results/, so every number in the
report comes from a saved result file.

Anything missing, or computed with the old 1e-4 curvature step, is written as
\\pending{} (red in the PDF) and listed at the end of this script's output.

  python scripts/make_report_assets.py            # MNIST MLP + transformer
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _common import ROOT

from landscape import hessian as Hs
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--mlp", default="mnist", help="results/<mlp> holds the MLP results")
ap.add_argument("--tfm", default="transformer")
ap.add_argument("--out", default="report")
a = ap.parse_args()

RES, OUT = ROOT / "results", ROOT / a.out
FIG, GEN = OUT / "figures", OUT / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
PEND = r"\pending{}"
missing = []
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "lines.linewidth": 1.2})


def load(rel, need_eps=False):
    p = RES / rel
    if not p.exists():
        missing.append(f"results/{rel}")
        return None, None
    meta, arr = S.load_result(p)
    if need_eps and meta.get("hvp_eps") != Hs.DEFAULT_REL_EPS:
        missing.append(f"results/{rel} (stale: computed before the curvature-step fix; rerun)")
        return None, None
    return meta, arr


def glob1(rel_dir, pattern):
    hits = sorted((RES / rel_dir).glob(pattern)) if (RES / rel_dir).exists() else []
    return str(hits[-1].relative_to(RES)) if hits else f"{rel_dir}/{pattern}"


macros = {}


def mac(name, value, fmt="{:.3g}"):
    macros[name] = PEND if value is None else fmt.format(value)


def _clean(v, fmt):
    return "0" if abs(v) < 1e-12 else fmt.format(v)


def pm(x, fmt="{:.2g}", fmt_sd="{:.2g}"):
    return f"{_clean(np.mean(x), fmt)}{{\\scriptsize$\\pm${_clean(np.std(x), fmt_sd)}}}"


# ------------------------------------------------------------------ trajectories (E4)
def trajectory_numbers(prefix, rel_dir):
    _, tr = load(f"{rel_dir}/trajectory.npz")
    if tr is None:
        for k in ("EvrOne", "EvrTwo", "Resid", "ResidLate", "RandRange", "PcaRange", "Walk"):
            mac(prefix + k, None)
        return None
    rel_p, idxs = tr["rel|PCA"][:-1], tr["idxs"][:-1]
    mac(prefix + "EvrOne", tr["evr"][0], "{:.2f}")
    mac(prefix + "EvrTwo", tr["evr"][:2].sum(), "{:.2f}")
    mac(prefix + "Resid", np.median(rel_p), "{:.2f}")
    mac(prefix + "ResidLate", np.median(rel_p[idxs >= tr["idxs"][-1] / 2]), "{:.2f}")
    mac(prefix + "RandRange", np.ptp(tr["xy|random (filter-norm.)"], axis=0).max(), "{:.1g}")
    mac(prefix + "PcaRange", np.ptp(tr["xy|PCA"], axis=0).max(), "{:.0f}")
    mac(prefix + "Walk", tr["evr_walk"][:2].sum(), "{:.2f}")
    return tr


trajectory_numbers("mTraj", f"{a.mlp}/E4_trajectory_sb_wd")
tr = trajectory_numbers("tTraj", f"{a.tfm}/E4_trajectory")
_, grid = load(glob1(f"{a.tfm}/E4_trajectory", "pca_grid_n*.npz"))
if tr is not None and grid is not None:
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
    for key, col, lab in (("PCA", PL.BLUE, "PCA"), ("random (filter-norm.)", PL.ORANGE, "random"),
                          ("init→final × random", PL.AQUA, "init→final × rand.")):
        ax[2].plot(tr["idxs"][:-1], tr[f"rel|{key}"][:-1], color=col, label=lab)
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("training step")
    ax[2].set_ylabel("rel. residual")
    ax[2].set_title("(c) part of path outside plane")
    ax[2].legend(loc="lower right", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="none",
                 handlelength=1.3)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "fig_trajectory.pdf")
    plt.close(fig)

# ------------------------------------------------------------------ plotting scale (E3-C)
# prefer the MLP's finer 31x31 grid; fall back to the transformer's 17x17 grid
src = a.mlp if list((RES / a.mlp / "E3_normalization").glob("grid_filter_r0.2_n*.npz")) else a.tfm
_, g1 = load(glob1(f"{src}/E3_normalization", "grid_filter_r1.0_n*.npz"))
_, g2 = load(glob1(f"{src}/E3_normalization", "grid_filter_r0.2_n*.npz"))
if g1 is not None:
    n_ = g1["train_loss"].shape[0]
    name_ = "the MNIST MLP" if src == "mnist" else ("the transformer" if src == a.tfm else f"the {src} MLP")
    macros["scaleSource"] = f"{name_} (final checkpoint, ${n_}\\times{n_}$ grid)"
else:
    mac("scaleSource", None)
if g1 is not None and g2 is not None:
    Z1, Z2 = g1["train_loss"], g2["train_loss"]
    x1, x2 = np.linspace(-1, 1, Z1.shape[0]), np.linspace(-0.2, 0.2, Z2.shape[0])
    fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.52))
    clip = float(np.quantile(Z1, 0.3))
    PL.contour(ax[0], x1, x1, Z1, levels=12, log=False, label_every=0, xlabel="α", ylabel="β")
    PL.contour(ax[1], x1, x1, Z1, levels=12, log=True, label_every=0, xlabel="α", ylabel="")
    PL.contour(ax[2], x1, x1, Z1, levels=np.linspace(Z1.min(), clip, 10), filled=True, xlabel="α", ylabel="")
    PL.contour(ax[3], x2, x2, Z2, levels=12, log=False, label_every=0, xlabel="α", ylabel="")
    for axx, t in zip(ax, ("(a) ±1, linear levels", "(b) ±1, log levels", "(c) ±1, colour clipped",
                           "(d) ±0.2, linear levels")):
        axx.set_title(t, fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.savefig(FIG / "fig_scale.pdf")
    plt.close(fig)

# ------------------------------------------------------------------ symmetry table (E3-A)
NORMS = ("none", "global", "layer", "filter")


def sym_rows(model, label_map):
    meta, z = load(f"{model}/E3_normalization/partA.npz", need_eps=True)
    rows = []
    for vi, lab in label_map:
        if z is None:
            rows.append(f"{lab} & " + " & ".join([PEND] * 4) + r" \\")
            continue
        names = meta["variants"]
        cells = []
        for n in NORMS:
            r = z[f"kappa|{n}|{names[vi]}"].mean() / z[f"kappa|{n}|{names[0]}"].mean()
            cells.append(r"\textbf{1}" if abs(r - 1) < 1e-6 else f"{r:.3g}")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return rows


rows = sym_rows(a.mlp, [(1, "MLP, uniform per-layer neuron rescale"), (2, "MLP, per-neuron rescale")])
_m, _z = S.load_result(RES / a.mlp / "E3_normalization/partA.npz") if (RES / a.mlp / "E3_normalization/partA.npz").exists() else (None, None)
if _z is not None and _m.get("hvp_eps") == Hs.DEFAULT_REL_EPS:
    _v = _m["variants"]
    for n, name in (("none", "symNeuronNone"), ("filter", "symNeuronFilter")):
        mac(name, _z[f"kappa|{n}|{_v[2]}"].mean() / _z[f"kappa|{n}|{_v[0]}"].mean(), "{:.2g}")
else:
    mac("symNeuronNone", None)
    mac("symNeuronFilter", None)
rows += [r"\midrule"] + sym_rows(a.tfm, [(1, "Transformer, per-dim.\\ $Q/K$ rescale"),
                                        (2, "Transformer, per-dim.\\ $V/O$ rescale")])
(GEN / "tab_symmetry.tex").write_text(
    "\\begin{tabular}{lcccc}\n\\toprule\nFunction-preserving rescaling & none & global & layer & filter \\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ train vs val (E2b)
def tv_rows(model, unit, name):
    meta, z = load(f"{model}/E2b_trainval/trainval.npz", need_eps=True)
    if z is None:
        return [f"{name} & " + " & ".join([PEND] * 5) + r" \\"]
    al = z["alphas"]
    i0 = len(al) // 2
    out = []
    for c in meta["ckpts"]:
        tr_, va_ = z[f"train|{c}"], z[f"val|{c}"]
        a_tr = np.abs(al[np.argmin(tr_, axis=1)])
        a_va = np.abs(al[np.argmin(va_, axis=1)])
        drop = 100 * (va_[:, i0] - va_.min(axis=1)) / va_[:, i0]
        out.append(f"{name}, {unit} {c} & {pm(a_tr)} & {pm(a_va)} & {pm(drop)} & "
                   f"{pm(z[f'ktrain|{c}'], '{:.3g}')} & {pm(z[f'kval|{c}'], '{:.3g}')} \\\\")
    return out


rows = tv_rows(a.mlp, "epoch", "MLP") + [r"\midrule"] + tv_rows(a.tfm, "step", "Transf.")
_m, _z = load(f"{a.mlp}/E2b_trainval/trainval.npz", need_eps=True)
if _z is not None:
    _al, _ck = _z["alphas"], _m["ckpts"]
    _i0 = len(_al) // 2
    _amin = lambda L: np.abs(_al[np.argmin(L, axis=1)])
    early = np.concatenate([_amin(_z[f"train|{c}"]) for c in _ck[:-1]])
    va_last = _z[f"val|{_ck[-1]}"]
    mac("tvTrainAlphaEarly", early.mean(), "{:.2g}")
    mac("tvTrainAlphaLast", _amin(_z[f"train|{_ck[-1]}"]).mean(), "{:.1g}")
    mac("tvValAlphaLast", _amin(va_last).mean(), "{:.2g}")
    mac("tvValOff", int((_amin(va_last) > 0).sum()), "{:d}")
    mac("tvValDropLast", 100 * np.mean((va_last[:, _i0] - va_last.min(axis=1)) / va_last[:, _i0]), "{:.1f}")
    mac("tvKappaRatio", _z[f"kval|{_ck[-1]}"].mean() / _z[f"ktrain|{_ck[-1]}"].mean(), "{:.1f}")
else:
    for k in ("tvTrainAlphaEarly", "tvTrainAlphaLast", "tvValAlphaLast", "tvValOff", "tvValDropLast", "tvKappaRatio"):
        mac(k, None)
(GEN / "tab_trainval.tex").write_text(
    "\\begin{tabular}{lccccc}\n\\toprule\n"
    "Checkpoint & $|\\alpha^*_{\\text{train}}|$ & $|\\alpha^*_{\\text{val}}|$ & val.\\ drop (\\%) & "
    "$\\kappa_{\\text{train}}$ & $\\kappa_{\\text{val}}$ \\\\\n\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ batch size x weight decay (E5)
meta, z = load(f"{a.mlp}/E5_sharpness/sharpness.npz", need_eps=True)
if z is None:
    rows = [r"\multicolumn{7}{c}{" + PEND + r"} \\"]
else:
    rows = [f"{lab} & {z['wnorm'][i]:.1f} & {z['train_loss'][i]:.4f} & {z['val_loss'][i]:.3f} & "
            f"{100 * z['val_acc'][i]:.2f} & {z['k_none'][i]:.3g}{{\\scriptsize$\\pm${z['k_none_sd'][i]:.2g}}} & "
            f"{z['k_filter'][i]:.3g}{{\\scriptsize$\\pm${z['k_filter_sd'][i]:.2g}}} \\\\"
            for i, lab in enumerate(meta["labels"])]
(GEN / "tab_sharpness.tex").write_text(
    "\\begin{tabular}{lcccccc}\n\\toprule\nMLP & $\\|\\theta\\|$ & train loss & val.\\ loss & val.\\ acc.\\ (\\%) & "
    "$\\kappa$ raw & $\\kappa$ filter \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ 1-D interpolations (E1, X1)
def interp_numbers(prefix, rel):
    _, z = load(rel)
    if z is None:
        for k in ("A", "B", "Max", "Barrier", "AccMin"):
            mac(prefix + k, None)
        return
    al = z["alphas"]
    i0, i1 = np.argmin(np.abs(al)), np.argmin(np.abs(al - 1))
    seg = slice(i0, i1 + 1)
    mac(prefix + "A", z["train_loss"][i0], "{:.3g}")
    mac(prefix + "B", z["train_loss"][i1], "{:.3g}")
    mac(prefix + "Max", z["train_loss"][seg].max(), "{:.3g}")
    mac(prefix + "Barrier", z["train_loss"][seg].max() - max(z["train_loss"][i0], z["train_loss"][i1]), "{:.3g}")
    mac(prefix + "AccMin", 100 * z["val_acc"][seg].min(), "{:.1f}")


interp_numbers("mSbLb", f"{a.mlp}/E1_sb_lb_nowd/interp.npz")
interp_numbers("mX", f"{a.mlp}/X1_seed0_seed1/interp.npz")
interp_numbers("tInit", f"{a.tfm}/E1_init_to_final/interp.npz")

log = ROOT / "runs" / f"{a.mlp}_mlp_sb_wd" / "log.csv"
if log.exists():
    with open(log) as f:
        last = list(csv.DictReader(f))[-1]
    mac("mValAcc", 100 * float(last["val_acc"]), "{:.2f}")
else:
    mac("mValAcc", None)
    missing.append(f"runs/{a.mlp}_mlp_sb_wd/log.csv")

lines = [r"\providecommand{\pending}{\textcolor{red}{\textbf{[pending]}}}"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(macros)} macros, tables and figures to {OUT}/")
if missing:
    print("pending (shown in red in the PDF):\n  " + "\n  ".join(sorted(set(missing))))
