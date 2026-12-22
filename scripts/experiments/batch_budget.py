"""E5b: how the small vs large batch comparison depends on the large-batch training budget.

At equal epochs (30), batch 4096 does 64x fewer SGD steps than batch 64 and stops at a
much higher training loss, so a sharpness gap mixes up "large batch" with "trained less".
Here we take large-batch runs trained for longer and longer (lr drops at the same
fractions of training), measure the E5 numbers for each, and plot them against the epoch
budget with the small-batch run as a horizontal line.

The "matched" large-batch run of a group is the one whose final training loss is closest
(as a ratio) to the small-batch run's. It gets a star and is saved in budget.npz.
Saves results/<tag>/budget.npz and budget.png/.pdf.

One group per weight decay setting:
    python3 -m scripts.experiments.batch_budget \\
        --sb runs/mnist_mlp_sb_wd   --lb runs/mnist_mlp_lb_wd runs/mnist_mlp_lb_wd_e60 ... \\
        --sb runs/mnist_mlp_sb_nowd --lb runs/mnist_mlp_lb_nowd ... --names wd no-wd --tag mnist/E5b_lb_budget
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from landscape import hessian
from landscape import plotting as PL
from landscape import runs
from landscape.results import results_dir, save_result
from landscape.sharpness import sharpness_summary

KEYS = ("wnorm", "train_loss", "val_loss", "val_acc", "k_none", "k_none_sd", "k_filter", "k_filter_sd")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sb", action="append", required=True, help="small-batch run (one per group)")
    parser.add_argument("--lb", action="append", nargs="+", required=True, help="large-batch runs of that group")
    parser.add_argument("--names", nargs="+", required=True, help="group names, e.g. wd no-wd")
    parser.add_argument("--k", type=int, default=10, help="random directions per model")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    args = parser.parse_args()
    if not len(args.sb) == len(args.lb) == len(args.names):
        parser.error("give one --sb, one --lb list and one name per group")
    return args


def final_step(run):
    return int(runs.read_log(run)["iter"][-1])


def measure_group(name, sb, lbs, k, arrays, meta):
    # fills arrays["<name>|..."] for one small-batch run and its large-batch runs
    ref = sharpness_summary(sb, k=k)
    lbs = sorted(lbs, key=lambda r: runs.read_config(r)["epochs"])
    rows = [sharpness_summary(r, k=k) for r in lbs]
    epochs = np.array([runs.read_config(r)["epochs"] for r in lbs])
    steps = np.array([final_step(r) for r in lbs])
    # matched = closest training loss to the small-batch run, on a log scale
    matched = int(np.argmin([abs(np.log(r["train_loss"] / ref["train_loss"])) for r in rows]))

    meta["sb"][name] = str(sb)
    meta["lb"][name] = [str(r) for r in lbs]
    meta["matched"][name] = str(lbs[matched])
    arrays[name + "|epochs"] = epochs
    arrays[name + "|steps"] = steps
    arrays[name + "|sb_steps"] = np.array(final_step(sb))
    arrays[name + "|matched"] = np.array(matched)
    for key in KEYS:
        arrays[name + "|" + key] = np.array([r[key] for r in rows])
        arrays[name + "|sb_" + key] = np.array(ref[key])

    print(f"[{name}] small batch: train {ref['train_loss']:.4g}  val {ref['val_loss']:.4f}  "
          f"|w| {ref['wnorm']:.1f}  κ_raw {ref['k_none']:.4g}  κ_filter {ref['k_filter']:.4g}")
    for i, r in enumerate(rows):
        note = "   <- matched training loss" if i == matched else ""
        print(f"   bs4096 {epochs[i]:4d} ep ({steps[i]:6d} steps): train {r['train_loss']:.4g}  "
              f"val {r['val_loss']:.4f}  |w| {r['wnorm']:.1f}  κ_raw {r['k_none']:.4g}  "
              f"κ_filter {r['k_filter']:.4g}{note}")


def plot(names, arrays, out):
    panels = [("train_loss", "(a) training loss", True), ("val_loss", "(b) validation loss", False),
              ("wnorm", "(c) weight norm ‖θ‖", False), ("k_none", "(d) κ, raw directions", True),
              ("k_filter", "(e) κ, filter-normalized", True), ("val_acc", "(f) validation accuracy (%)", False)]
    colors = dict(zip(names, [PL.BLUE, PL.ORANGE, PL.AQUA, PL.INK2]))
    all_epochs = np.concatenate([arrays[n + "|epochs"] for n in names])
    ticks = sorted(set(all_epochs.tolist()))

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.0))
    for ax, (key, title, log_y) in zip(axes.ravel(), panels):
        scale = 100 if key == "val_acc" else 1
        for name in names:
            ep = arrays[name + "|epochs"]
            v = scale * arrays[name + "|" + key]
            m = int(arrays[name + "|matched"])
            ax.plot(ep, v, "o-", color=colors[name], ms=3.5, label=f"batch 4096, {name}")
            ax.plot(ep[m], v[m], "*", color=colors[name], ms=11, mec="white", mew=0.6, zorder=5)
            ax.axhline(scale * arrays[name + "|sb_" + key], color=colors[name], ls="--", lw=1.0,
                       label=f"batch 64, {name} (30 ep)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(e) for e in ticks], fontsize=6.5, rotation=45)
        ax.minorticks_off()
        if log_y:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("large-batch epoch budget", fontsize=8)
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle("Batch 4096 trained for longer (same schedule shape) vs. batch 64 at 30 epochs; "
                 "★ = budget with matched training loss", fontsize=8.5, y=1.0)
    fig.tight_layout()
    PL.save(fig, out / "budget")


def main():
    args = parse_args()
    arrays = {}
    meta = dict(k=args.k, **hessian.method_meta(), groups=args.names, sb={}, lb={}, matched={})
    for name, sb, lbs in zip(args.names, args.sb, args.lb):
        measure_group(name, sb, lbs, args.k, arrays, meta)
    out = results_dir(args.tag)
    save_result(out / "budget.npz", meta, **arrays)
    plot(args.names, arrays, out)


if __name__ == "__main__":
    main()
