"""E3-A: which symmetries of the network does each normalization cancel?

We make copies of the checkpoint that compute exactly the same function, by rescaling
weights, and slice all of them along the same raw random draws with every normalization
(none, global, layer, filter). If a normalization handles a symmetry, the copies give the
same slices. As a single number we use the mean curvature d^T H d at the center of the
rescaled copy divided by that of the original (1 = the normalization cancels it).

    MLP          rescale whole layers uniformly   |  a different factor for every neuron
    transformer  rescale query/key per dimension  |  rescale value/output per dimension

Saves results/<tag>/partA.npz (cache) and partA_symmetries.png/.pdf.

    python3 -m scripts.experiments.symmetries --ref runs/mnist_mlp_sb_wd --tag mnist/E3_normalization
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter

from landscape import directions as D
from landscape import hessian
from landscape import params as P
from landscape import plotting as PL
from landscape import surfaces, tasks
from landscape.models import mlp
from landscape.models import transformer as tfm
from landscape.results import load_meta, load_result, results_dir, save_result
from scripts.common import checkpoint_label, load_ref


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="run[@checkpoint]")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    parser.add_argument("--k", type=int, default=8, help="random directions per case")
    parser.add_argument("--n1", type=int, default=21, help="points per 1-D slice")
    parser.add_argument("--factor", type=float, default=4.0, help="rescaling factors are in [1/f, f]")
    return parser.parse_args()


def equivalent_networks(cfg, params, factor):
    """The checkpoint and two rescaled copies of it that compute exactly the same function."""
    rng = np.random.default_rng(1234)
    log_f = np.log(factor)

    if cfg["model"] == "mlp":
        widths = [params[f"W{l}"].shape[1] for l in range(mlp.n_layers(params) - 1)]
        # whole layers: times factor on even hidden layers, divided by factor on odd ones
        uniform = params
        for l, width in enumerate(widths):
            f = factor if l % 2 == 0 else 1 / factor
            uniform = mlp.rescale_neurons(uniform, l, np.full(width, f))
        # a random factor in [1/factor, factor] for every neuron
        per_neuron = params
        for l, width in enumerate(widths):
            per_neuron = mlp.rescale_neurons(per_neuron, l, np.exp(rng.uniform(-log_f, log_f, width)))
        return {"original": params, "uniform per-layer rescale": uniform, "per-neuron rescale": per_neuron}

    n_layer = cfg["model_cfg"]["n_layer"]
    d = cfg["model_cfg"]["d_model"]
    qk = params
    vo = params
    for l in range(n_layer):
        qk = tfm.rescale_qk(qk, l, np.exp(rng.uniform(-log_f, log_f, d)))
        vo = tfm.rescale_vo(vo, l, np.exp(rng.uniform(-log_f, log_f, d)))
    return {"original": params, "per-dim Q/K rescale": qk, "per-dim V/O rescale": vo}


def compute(cfg, spec, variants, k, alphas):
    # 1-D slices and curvatures for every (normalization, network) pair, k direction seeds each
    evaluate = tasks.eval_fn(cfg, which=("train",))
    grad_fn = tasks.grad_fn(cfg)
    curves, kappa = {}, {}
    for norm in D.NORMALIZATIONS:
        for name, q in variants.items():
            cs, ks = [], []
            for seed in range(k):
                d = D.random_directions(q, spec, seed=seed, n=1, norm=norm)[0]
                cs.append(surfaces.slice_1d(evaluate, q, d, alphas)["train_loss"])
                ks.append(hessian.directional_curvature(grad_fn, q, d))
            curves[(norm, name)] = np.array(cs)
            kappa[(norm, name)] = np.array(ks)
        print(f"  {norm} done", flush=True)
    return curves, kappa


def load_cached(cache):
    # the .npz keys look like "curve|<norm>|<network>" and "kappa|<norm>|<network>"
    _, z = load_result(cache)
    curves, kappa = {}, {}
    for key, v in z.items():
        if key.startswith("curve|"):
            _, norm, name = key.split("|")
            curves[(norm, name)] = v
        elif key.startswith("kappa|"):
            _, norm, name = key.split("|")
            kappa[(norm, name)] = v
    return z["alphas"], curves, kappa


def minor_tick_label(v, _):
    # label only the 2, 3 and 5 minor ticks of the log axis
    if v > 0 and round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5):
        return f"{v:g}"
    return ""


def plot(label, names, alphas, curves, ratios, k, out):
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
    styles = [(PL.BLUE, "-"), (PL.ORANGE, "--"), (PL.AQUA, ":")]
    for ax, norm in zip(axes, D.NORMALIZATIONS):
        for (color, ls), name in zip(styles, names):
            ax.plot(alphas, curves[(norm, name)].mean(0), color=color, ls=ls, lw=2.2 if ls == ":" else 1.8,
                    label=name)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(FuncFormatter(minor_tick_label))
        ax.tick_params(axis="y", which="minor", labelsize=6.5)
        ratio_text = "  ".join(f"κ{i + 1}/κ0 = {ratios[(norm, name)]:.3g}" for i, name in enumerate(names[1:]))
        ax.set_title(f"{norm}\n{ratio_text}", fontsize=8)
        ax.set_xlabel("α")
    axes[0].set_ylabel(f"train loss (mean of {k} dirs)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"{i}: {n}" for i, n in enumerate(labels)], loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{label}: three functionally identical networks (0, 1, 2) sliced along the same raw random "
                 f"draws.  κi = mean over {k} directions of dᵀHd at the centre; κi/κ0 = 1 means invariant",
                 fontsize=8, y=1.04)
    fig.tight_layout()
    PL.save(fig, out / "partA_symmetries")


def main():
    args = parse_args()
    cfg, params, run, idx = load_ref(args.ref)
    spec = tasks.spec(cfg, params)
    out = results_dir(args.tag)
    label = f"{run.name} ({checkpoint_label(cfg, idx, run)})"

    variants = equivalent_networks(cfg, params, args.factor)
    names = list(variants)
    # sanity check: same loss, different weight norms
    evaluate = tasks.eval_fn(cfg, which=("train",))
    for name, q in variants.items():
        print(f"{name:28s} train loss {evaluate(q)['train_loss']:.6f}  weight norm {P.weight_norm(q, spec):.2f}")

    cache = out / "partA.npz"
    meta = load_meta(cache)
    if meta.get("k") == args.k and hessian.is_current(meta):
        alphas, curves, kappa = load_cached(cache)
    else:
        alphas = np.linspace(-1, 1, args.n1)
        curves, kappa = compute(cfg, spec, variants, args.k, alphas)
    arrays = {"alphas": alphas}
    for (norm, name), c in curves.items():
        arrays[f"curve|{norm}|{name}"] = c
    for (norm, name), c in kappa.items():
        arrays[f"kappa|{norm}|{name}"] = c
    save_result(cache, dict(ref=args.ref, variants=names, k=args.k, **hessian.method_meta()), **arrays)

    # mean curvature of the rescaled copy / of the original. 1 means the normalization cancels it
    ratios = {}
    for norm in D.NORMALIZATIONS:
        for name in names[1:]:
            ratios[(norm, name)] = float(kappa[(norm, name)].mean() / kappa[(norm, names[0])].mean())
    plot(label, names, alphas, curves, ratios, args.k, out)

    for (norm, name), ratio in ratios.items():
        per_dir = kappa[(norm, name)] / kappa[(norm, names[0])]
        print(f"  curvature ratio {norm:7s} {name:28s} {ratio:.4g}   "
              f"(per direction {np.min(per_dir):.3g} to {np.max(per_dir):.3g})")


if __name__ == "__main__":
    main()
