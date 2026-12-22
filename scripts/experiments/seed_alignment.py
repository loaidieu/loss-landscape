"""X2 (optional extension): does permutation alignment remove the barrier between seeds?

For every pair of MLPs in a group (same settings, different seeds) we interpolate
L((1 - a) theta_A + a theta_B) on [0, 1] twice: as trained, and after reordering B's
hidden units to match A by weight matching (landscape/alignment.py). The loss barrier
is the largest rise of the loss above the straight line between the two end losses
(Frankle et al. 2020, Entezari et al. 2022). The accuracy barrier is the largest drop
below the line between the end accuracies.
Saves results/<tag>/align.npz and align.png/.pdf.

    python3 -m scripts.experiments.seed_alignment \\
        --group "wd" runs/mnist_mlp_sb_wd runs/mnist_mlp_sb_wd_seed1 runs/mnist_mlp_sb_wd_seed2 \\
        --tag mnist/X2_alignment
"""
import argparse
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

from landscape import alignment
from landscape import plotting as PL
from landscape import runs, surfaces, tasks
from landscape.results import results_dir, save_result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", nargs="+", action="append", required=True, help="NAME RUN RUN [RUN ...]")
    parser.add_argument("--n", type=int, default=25, help="points on the line from A to B")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    return parser.parse_args()


def barrier(curve, alphas, sign=1):
    # largest rise of the curve above the line between its two ends (sign=-1: largest drop below)
    line = (1 - alphas) * curve[0] + alphas * curve[-1]
    return float(np.max(sign * (curve - line)))


def compare_pair(name, i, j, evaluate, theta_a, theta_b, alphas, arrays):
    # interpolate A -> B as trained and after aligning B to A; returns two result rows
    perms, n_sweeps = alignment.weight_matching(theta_a, theta_b)
    theta_b_aligned = alignment.apply_permutations(theta_b, perms)
    change = abs(evaluate(theta_b_aligned)["train_loss"] - evaluate(theta_b)["train_loss"])
    assert change < 1e-6, f"alignment changed the function ({change:g})"
    moved = np.mean([np.mean(p != np.arange(len(p))) for p in perms])  # fraction of units that moved

    rows = []
    for kind, q in [("naive", theta_b), ("aligned", theta_b_aligned)]:
        r = surfaces.interpolate(evaluate, theta_a, q, alphas)
        for k, v in r.items():
            arrays[f"{name}|{i}-{j}|{kind}|{k}"] = v
        rows.append(dict(group=name, pair=f"{i}-{j}", kind=kind,
                         loss_barrier=barrier(r["train_loss"], alphas),
                         val_loss_barrier=barrier(r["val_loss"], alphas),
                         acc_barrier=100 * barrier(r["val_acc"], alphas, sign=-1),
                         max_train=float(r["train_loss"].max())))

    print(f"[{name}] seeds {i}-{j}: {n_sweeps} weight matching sweeps, {100 * moved:.0f}% of units moved | "
          f"train-loss barrier {rows[0]['loss_barrier']:.3f} -> {rows[1]['loss_barrier']:.3f}; "
          f"val-accuracy barrier {rows[0]['acc_barrier']:.1f} -> {rows[1]['acc_barrier']:.1f} points")
    return rows


def plot(names, rows, arrays, alphas, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    # (a) the seed 0 -> seed 1 line for every group
    ax = axes[0]
    for name, color in zip(names, [PL.BLUE, PL.ORANGE]):
        for kind, ls in [("naive", "-"), ("aligned", "--")]:
            ax.plot(alphas, arrays[f"{name}|0-1|{kind}|train_loss"], color=color, ls=ls, label=f"{name}, {kind}")
    ax.set_yscale("log")
    ax.set_xlabel("α   (0 = seed 0, 1 = seed 1)")
    ax.set_ylabel("training loss")
    ax.set_title("(a) seed 0 → seed 1", fontsize=8.5)
    ax.legend(fontsize=6.5)

    # (b) barrier over all pairs
    ax = axes[1]
    x = np.arange(len(names))
    for offset, kind, color in [(-0.18, "naive", PL.INK2), (0.18, "aligned", PL.AQUA)]:
        values = [[r["loss_barrier"] for r in rows if r["group"] == n and r["kind"] == kind] for n in names]
        ax.bar(x + offset, [np.mean(v) for v in values], width=0.34, yerr=[np.std(v) for v in values], capsize=2,
               color=color, label=kind, error_kw=dict(lw=0.8))
    ax.set_xticks(x, names)
    ax.set_ylabel("train-loss barrier")
    ax.set_title("(b) barrier, mean ± s.d. over seed pairs", fontsize=8.5)
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    PL.save(fig, out / "align")


def main():
    args = parse_args()
    alphas = np.linspace(0, 1, args.n)
    arrays = {"alphas": alphas}
    rows = []
    groups = {}
    for name, *group_runs in args.group:
        if len(group_runs) < 2:
            raise SystemExit(f"group {name} needs at least two runs")
        groups[name] = group_runs
        evaluate = tasks.eval_fn(runs.read_config(group_runs[0]))  # all pairs use the first run's data
        nets = [runs.load_checkpoint(r) for r in group_runs]
        for i, j in combinations(range(len(group_runs)), 2):
            rows += compare_pair(name, i, j, evaluate, nets[i], nets[j], alphas, arrays)

    for key in ["loss_barrier", "val_loss_barrier", "acc_barrier"]:
        arrays[key] = np.array([r[key] for r in rows])
    # the meta only keeps the text fields of each row; the numbers are in the arrays
    row_info = [dict(group=r["group"], pair=r["pair"], kind=r["kind"]) for r in rows]
    out = results_dir(args.tag)
    save_result(out / "align.npz", dict(groups=groups, rows=row_info), **arrays)

    for name in groups:
        for kind in ["naive", "aligned"]:
            sel = [r for r in rows if r["group"] == name and r["kind"] == kind]
            lb = np.array([r["loss_barrier"] for r in sel])
            ab = np.array([r["acc_barrier"] for r in sel])
            print(f"[{name}] {kind:8s} over {len(sel)} pairs: "
                  f"train-loss barrier {lb.mean():.3f} ± {lb.std():.3f}, "
                  f"val-accuracy barrier {ab.mean():.1f} ± {ab.std():.1f} points")
    plot(list(groups), rows, arrays, alphas, out)


if __name__ == "__main__":
    main()
