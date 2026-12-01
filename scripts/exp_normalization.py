"""E3 - How normalization and plotting scale change the apparent landscape.

Part A (symmetry test). Build models that compute *exactly the same function* as
the checkpoint (function-preserving rescalings) and slice each of them along the
same raw random draws, under every normalization. A normalization "handles" a
symmetry if the equivalent models give identical slices.
    MLP:          uniform per-layer neuron rescaling | per-neuron rescaling
    transformer:  per-dimension Q/K rescaling        | per-dimension V/O rescaling
Part B. The same random plane under none / global / layer / filter normalization.
Part C. One filter-normalized slice drawn with different axis ranges, contour
levels, clipping and as a 3-D surface.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from _common import ROOT, ckpt_label, load_ref

from landscape import directions as D
from landscape import experiment as E
from landscape import hessian as Hs
from landscape import plotting as PL
from landscape import surfaces as S
from landscape.models import mlp
from landscape.models import transformer as tfm

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="run[@ckpt]")
ap.add_argument("--tag", required=True)
ap.add_argument("--k", type=int, default=8, help="random directions per condition (part A)")
ap.add_argument("--n1", type=int, default=21, help="points per 1-D slice")
ap.add_argument("--n2", type=int, default=31, help="2-D grid size")
ap.add_argument("--factor", type=float, default=4.0, help="rescaling factors in [1/f, f]")
ap.add_argument("--parts", default="ABC")
a = ap.parse_args()

cfg, p, run, idx = load_ref(a.ref)
sp = E.spec(cfg, p)
out = ROOT / "results" / a.tag
lbl = f"{run.name} ({ckpt_label(cfg, idx, run)})"
rng = np.random.default_rng(1234)
lf = np.log(a.factor)

# ----------------------------------------------------------------- part A
if "A" in a.parts:
    ev_tr = E.eval_fn(cfg, which=("train",))
    if cfg["model"] == "mlp":
        h = [p[f"W{l}"].shape[1] for l in range(mlp.n_layers(p) - 1)]
        v1 = p
        for l in range(len(h)):
            v1 = mlp.rescale_neurons(v1, l, np.full(h[l], a.factor if l % 2 == 0 else 1 / a.factor))
        v2 = p
        for l in range(len(h)):
            v2 = mlp.rescale_neurons(v2, l, np.exp(rng.uniform(-lf, lf, h[l])))
        variants = {"original": p, "uniform per-layer rescale": v1, "per-neuron rescale": v2}
    else:
        L, d = cfg["model_cfg"]["n_layer"], cfg["model_cfg"]["d_model"]
        v1, v2 = p, p
        for l in range(L):
            v1 = tfm.rescale_qk(v1, l, np.exp(rng.uniform(-lf, lf, d)))
            v2 = tfm.rescale_vo(v2, l, np.exp(rng.uniform(-lf, lf, d)))
        variants = {"original": p, "per-dim Q/K rescale": v1, "per-dim V/O rescale": v2}
    base = {n: ev_tr(q)["train_loss"] for n, q in variants.items()}
    print("loss of equivalent models:", {n: f"{v:.6f}" for n, v in base.items()})
    print("weight norms:", {n: f"{E.weight_norm(q, sp):.2f}" for n, q in variants.items()})
    alphas = np.linspace(-1, 1, a.n1)
    names = list(variants)
    curves, kappa = {}, {}
    cacheA = out / "partA.npz"
    metaA = S.load_result(cacheA)[0] if cacheA.exists() else {}
    if metaA.get("k") == a.k and metaA.get("hvp_eps") == Hs.DEFAULT_REL_EPS:
        _, z = S.load_result(cacheA)
        alphas = z["alphas"]
        for key, v in z.items():
            if key.startswith(("curve|", "kappa|")):
                kind, norm, nm = key.split("|")
                (curves if kind == "curve" else kappa)[(norm, nm)] = v
    else:
        gfn = E.grad_fn(cfg)
        for norm in D.NORMALIZATIONS:
            for name, q in variants.items():
                cs, ks = [], []
                for s in range(a.k):
                    (dd,) = D.random_directions(q, sp, seed=s, n=1, norm=norm)
                    cs.append(S.slice_1d(ev_tr, q, dd, alphas)["train_loss"])
                    ks.append(Hs.directional_curvature(gfn, q, dd))
                curves[(norm, name)], kappa[(norm, name)] = np.array(cs), np.array(ks)
            print(f"  part A: {norm} done", flush=True)
    # scale-free invariance measure: ratio of mean directional curvature d^T H d at the centre
    # (= second derivative of the 1-D slice at alpha = 0) between equivalent models; 1 = invariant.
    disc = {(norm, nm): float(kappa[(norm, nm)].mean() / kappa[(norm, names[0])].mean())
            for norm in D.NORMALIZATIONS for nm in names[1:]}
    S.save_result(out / "partA.npz", dict(ref=a.ref, variants=names, k=a.k, hvp_eps=Hs.DEFAULT_REL_EPS),
                  alphas=alphas,
                  **{f"curve|{n}|{v}": c for (n, v), c in curves.items()},
                  **{f"kappa|{n}|{v}": c for (n, v), c in kappa.items()})
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=False)
    styles = [(PL.BLUE, "-"), (PL.ORANGE, "--"), (PL.AQUA, ":")]
    for ax, norm in zip(axes, D.NORMALIZATIONS):
        for (col, ls), nm in zip(styles, names):
            ax.plot(alphas, curves[(norm, nm)].mean(0), color=col, ls=ls, lw=1.8 if ls != ":" else 2.2,
                    label=nm)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda v, _: f"{v:g}" if v > 0 and round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
        ax.tick_params(axis="y", which="minor", labelsize=6.5)
        ax.set_title(f"{norm}\n" + "  ".join(f"κ{i + 1}/κ0 = {disc[(norm, nm)]:.3g}"
                                             for i, nm in enumerate(names[1:])), fontsize=8)
        ax.set_xlabel("α")
    axes[0].set_ylabel(f"train loss (mean of {a.k} dirs)")
    hs_, ls_ = axes[0].get_legend_handles_labels()
    fig.legend(hs_, [f"{i}: {n}" for i, n in enumerate(ls_)], loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{lbl}: three functionally identical networks (0, 1, 2) sliced along the same raw random "
                 f"draws.  κi = mean over {a.k} directions of dᵀHd at the centre; κi/κ0 = 1 means invariant",
                 fontsize=8, y=1.04)
    fig.tight_layout()
    PL.save(fig, out / "partA_symmetries")
    for (norm, nm), v in disc.items():
        print(f"  curvature ratio {norm:7s} {nm:28s} {v:.4g}   "
              f"(per-direction ratios {np.min(kappa[(norm, nm)] / kappa[(norm, names[0])]):.3g}"
              f"–{np.max(kappa[(norm, nm)] / kappa[(norm, names[0])]):.3g})")

ev = E.eval_fn(cfg)
xs = np.linspace(-1, 1, a.n2)


def grid(norm, rng_=1.0, n=a.n2):
    cache = out / f"grid_{norm}_r{rng_}_n{n}.npz"
    if cache.exists():
        return S.load_result(cache)[1]
    d1, d2 = D.random_directions(p, sp, seed=0, norm=norm)
    xs_ = np.linspace(-rng_, rng_, n)
    g = S.slice_2d(ev, p, d1, d2, xs_, xs_)
    S.save_result(cache, dict(ref=a.ref, norm=norm, range=rng_, n=n), **g)
    return g


# ----------------------------------------------------------------- part B
if "B" in a.parts:
    gs = {norm: grid(norm) for norm in D.NORMALIZATIONS}
    c0 = gs["filter"]["train_loss"][a.n2 // 2, a.n2 // 2]
    levels = np.geomspace(max(c0, 1e-4), 20 * max(c0, 0.05), 16)
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9))
    for ax, norm in zip(axes, D.NORMALIZATIONS):
        Z = gs[norm]["train_loss"]
        PL.contour(ax, xs, xs, Z, levels=levels, log=True, label_every=4, ylabel="β" if norm == "none" else "")
        frac = np.mean(Z <= levels[-1])
        ax.set_title(f"{norm}\nmax {Z.max():.3g} · {100 * frac:.0f}% of grid below top level", fontsize=8)
    fig.suptitle(f"{lbl}: same seed, same contour levels ({levels[0]:.2g}–{levels[-1]:.2g}, log); "
                 f"only the normalization differs", fontsize=8, y=1.03)
    fig.tight_layout()
    PL.save(fig, out / "partB_normalizations")

# ----------------------------------------------------------------- part C
if "C" in a.parts:
    g1, g02 = grid("filter", 1.0), grid("filter", 0.2)
    xs02 = np.linspace(-0.2, 0.2, a.n2)
    Z1, Z02 = g1["train_loss"], g02["train_loss"]
    c0 = Z1[a.n2 // 2, a.n2 // 2]
    fig = plt.figure(figsize=(9.6, 6.0))
    ax = fig.add_subplot(2, 3, 1)
    PL.contour(ax, xs, xs, Z1, levels=15, log=False, label_every=3)
    ax.set_title("range ±1, 15 linear levels", fontsize=8)
    ax = fig.add_subplot(2, 3, 2)
    PL.contour(ax, xs, xs, Z1, levels=15, log=True, label_every=3)
    ax.set_title("range ±1, 15 log-spaced levels", fontsize=8)
    ax = fig.add_subplot(2, 3, 3)
    vclip = float(np.quantile(Z1, 0.3))
    PL.contour(ax, xs, xs, Z1, levels=np.linspace(Z1.min(), vclip, 12), filled=True, center=True)
    ax.set_title(f"range ±1, colour clipped at {vclip:.2g}\n(30th percentile)", fontsize=8)
    ax = fig.add_subplot(2, 3, 4)
    PL.contour(ax, xs02, xs02, Z02, levels=15, log=False, label_every=3)
    ax.set_title("range ±0.2, 15 linear levels", fontsize=8)
    PL.surface3d(fig, 235, xs, xs, Z1, title="3-D surface, range ±1")
    PL.surface3d(fig, 236, xs02, xs02, Z02, title="3-D surface, range ±0.2")
    fig.suptitle(f"{lbl}: one filter-normalized random plane (train loss, centre {c0:.3g}), drawn six ways",
                 fontsize=8.5)
    fig.tight_layout()
    PL.save(fig, out / "partC_plotting_scale")
print("done")
