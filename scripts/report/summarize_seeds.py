"""The main numbers of the report as mean ± s.d. over 3 training seeds.

    E5   batch-size comparison, recomputed for every seed of every setting
    E2b  train vs validation at the last checkpoint (MLP and transformer)
    E3-A symmetry test of the normalizations (MLP and transformer)
    E4   trajectory plots: PCA variance, residual, contour gap (MLP and transformer)
    X2   barrier between seeds, as trained and after alignment
    E6   Hessian eigenvalues vs random-direction curvature

Writes results/seeds/summary.json and summary.txt, and prints the table.

    python3 -m scripts.report.summarize_seeds
"""
import argparse

import numpy as np

from landscape import runs
from landscape.paths import RESULTS_DIR, RUNS_DIR
from landscape.results import load_result
from landscape.sharpness import sharpness_summary
from scripts.report.seed_stats import SEEDS, SummaryTable, load_if_exists, mean_sd, seed_suffix

MODELS = ("mnist", "transformer")
BATCH_SETTINGS = [
    ("bs64 wd", "mnist_mlp_sb_wd"),
    ("bs4096 wd, 30 ep", "mnist_mlp_lb_wd"),
    ("bs4096 wd, 960 ep", "mnist_mlp_lb_wd_e960"),
    ("bs64 no-wd", "mnist_mlp_sb_nowd"),
    ("bs4096 no-wd, 30 ep", "mnist_mlp_lb_nowd"),
    ("bs4096 no-wd, 384 ep", "mnist_mlp_lb_nowd_e384"),
]
TRAJECTORY_RESULTS = {"mnist": ("mnist/E4_trajectory_sb_wd", "mnist_mlp_sb_wd"),
                      "transformer": ("transformer/E4_trajectory", "tfm_L2_d64")}


def ratio_over_seeds(e5, large, small, key):
    # large-batch / small-batch, paired by seed
    return mean_sd(np.array(e5[large][key]["values"]) / np.array(e5[small][key]["values"]))


def batch_size(table):
    """E5: every metric per setting, and large/small batch ratios paired by seed."""
    e5 = {}
    for label, base in BATCH_SETTINGS:
        run_dirs = [RUNS_DIR / (base + seed_suffix(s)) for s in SEEDS]
        if not all(r.exists() for r in run_dirs):
            table.note(f"E5 {label}: missing runs, skipped")
            continue
        per_seed = [sharpness_summary(r, k=10) for r in run_dirs]
        e5[label] = {}
        for key in ["wnorm", "train_loss", "val_loss", "val_acc", "k_none", "k_filter"]:
            e5[label][key] = mean_sd([p[key] for p in per_seed])

    table.section("E5: batch size x weight decay (MNIST MLP), mean ± s.d. over 3 seeds")
    for label, d in e5.items():
        for key in ["train_loss", "val_acc", "wnorm", "k_none", "k_filter"]:
            table.row(f"{label}: {key}", d[key])

    groups = [("wd", "bs64 wd", "bs4096 wd, 30 ep", "bs4096 wd, 960 ep"),
              ("no-wd", "bs64 no-wd", "bs4096 no-wd, 30 ep", "bs4096 no-wd, 384 ep")]
    for wd, small, equal, matched in groups:
        if not (small in e5 and equal in e5 and matched in e5):
            continue
        for name, large in [("equal epochs", equal), ("matched loss", matched)]:
            for key in ["k_filter", "k_none"]:
                r = ratio_over_seeds(e5, large, small, key)
                e5[f"ratio {wd} {name} {key}"] = r
                table.row(f"ratio large/small batch, {wd}, {name}, {key}", r)
        r = ratio_over_seeds(e5, matched, small, "train_loss")
        e5[f"train loss ratio {wd} matched"] = r
        table.row(f"train-loss ratio large/small batch, {wd}, matched budget", r)

    # with weight decay, is the small-batch model sharper along raw directions? (the paper's "flip")
    if "bs64 wd" in e5 and "bs4096 wd, 960 ep" in e5:
        small = e5["bs64 wd"]["k_none"]["values"]
        large = e5["bs4096 wd, 960 ep"]["k_none"]["values"]
        flip = [a > b for a, b in zip(small, large)]
        table.note(f"raw-direction flip (small batch sharper than large, with wd) in seeds: {flip}")
        e5["raw flip per seed"] = flip
    table.summary["E5"] = e5


def train_vs_val(table, model):
    """E2b at the last checkpoint: off-center validation minima and the curvature ratio."""
    per_seed = []
    for s in SEEDS:
        meta, z = load_if_exists(f"{model}/E2b_trainval{seed_suffix(s)}/trainval.npz")
        if z is None:
            table.note(f"E2b {model}: missing seeds, skipped")
            return
        alphas = z["alphas"]
        first, last = meta["ckpts"][0], meta["ckpts"][-1]
        val_alpha = np.abs(alphas[np.argmin(z[f"val|{last}"], axis=1)])  # |alpha*| per direction
        per_seed.append(dict(val_off=int((val_alpha > 0).sum()),
                             val_alpha=float(val_alpha.mean()),
                             kappa_ratio=float(z[f"kval|{last}"].mean() / z[f"ktrain|{last}"].mean()),
                             k_first=float(z[f"ktrain|{first}"].mean()),
                             k_last=float(z[f"ktrain|{last}"].mean()),
                             n_dirs=int(z[f"val|{last}"].shape[0])))

    tv = {key: mean_sd([p[key] for p in per_seed]) for key in per_seed[0]}
    tv["growth"] = mean_sd([p["k_last"] / p["k_first"] for p in per_seed])
    table.summary[f"E2b {model}"] = tv
    table.section(f"E2b: train vs val at the last checkpoint ({model}), over 3 seeds")
    table.row("directions with off-centre validation minimum (of 5)", tv["val_off"], "{:.2g}")
    table.row("mean |alpha*| of validation minimum", tv["val_alpha"])
    table.row("kappa_val / kappa_train", tv["kappa_ratio"])
    table.row("training curvature growth, first -> last checkpoint", tv["growth"])


def symmetries(table, model):
    """E3-A: curvature ratio rescaled / original for every normalization and rescaling."""
    per_seed = []
    for s in SEEDS:
        meta, z = load_if_exists(f"{model}/E3_normalization{seed_suffix(s)}/partA.npz")
        if z is None:
            table.note(f"E3-A {model}: missing seeds, skipped")
            return
        v = meta["variants"]  # [original, rescaled 1, rescaled 2]
        ratios = {}
        for norm in ["none", "global", "layer", "filter"]:
            for i in [1, 2]:
                rescaled = z[f"kappa|{norm}|{v[i]}"].mean()
                original = z[f"kappa|{norm}|{v[0]}"].mean()
                ratios[f"{norm}|{v[i]}"] = float(rescaled / original)
        per_seed.append(ratios)

    table.summary[f"E3A {model}"] = {key: mean_sd([p[key] for p in per_seed]) for key in per_seed[0]}
    table.section(f"E3-A: curvature ratio rescaled / original ({model}), over 3 seeds")
    for key, d in table.summary[f"E3A {model}"].items():
        table.row(key, d)


def trajectories(table, model):
    """E4: PCA variance vs random walk, part of late training outside the plane, contour gap."""
    tag, run = TRAJECTORY_RESULTS[model]
    per_seed = []
    for s in SEEDS:
        _, tr = load_if_exists(f"{tag}{seed_suffix(s)}/trajectory.npz")
        run_dir = RUNS_DIR / (run + seed_suffix(s))
        if tr is None or not (run_dir / "log.csv").exists():
            table.note(f"E4 {model}: missing seeds, skipped")
            return
        log = runs.read_log(run_dir)
        idx, rel = tr["idxs"], tr["rel|PCA"]
        first_half = (idx > 0) & (idx <= idx[-1] / 2)
        second_half = (idx >= idx[-1] / 2) & (idx < idx[-1])
        # true loss / contour value, over the first half of training
        gap = np.median(log["train_loss"][first_half] / tr["surf_train"][first_half])
        per_seed.append(dict(evr2=float(tr["evr"][:2].sum()),
                             walk=float(tr["evr_walk"][:2].sum()),
                             resid_late=float(np.median(rel[second_half])),
                             gap_first_half=float(gap)))

    table.summary[f"E4 {model}"] = {key: mean_sd([p[key] for p in per_seed]) for key in per_seed[0]}
    table.section(f"E4: trajectory plots ({model}), over 3 seeds")
    for key, d in table.summary[f"E4 {model}"].items():
        table.row(key, d)


def alignment(table):
    """X2: loss and accuracy barriers between seeds, naive vs aligned."""
    meta, z = load_if_exists("mnist/X2_alignment/align.npz")
    if z is None:
        return
    rows = meta["rows"]
    x2 = {}
    for group in meta["groups"]:
        for kind in ["naive", "aligned"]:
            sel = [i for i, r in enumerate(rows) if r["group"] == group and r["kind"] == kind]
            for key in ["loss_barrier", "acc_barrier"]:
                x2[f"{group} {kind} {key}"] = mean_sd(z[key][sel])
    table.summary["X2"] = x2
    table.section("X2: barrier between seeds, naive vs aligned (3 pairs per group)")
    for key, d in x2.items():
        table.row(key, d)


def hessians(table, model):
    """E6: extreme eigenvalues and random-direction curvature (labels look like "<name>|<seed>")."""
    files = sorted((RESULTS_DIR / model).glob("E6_hessian*/hessian.npz"))  # one file, or one per seed
    if not files:
        return
    labels = []
    z = {}
    for f in files:
        meta_f, z_f = load_result(f)
        labels += meta_f["labels"]
        for key, v in z_f.items():
            z[key] = np.concatenate([z[key], v]) if key in z else v

    groups = {}  # name -> row indices of its seeds
    for i, label in enumerate(labels):
        name = label.rsplit("|", 1)[0]
        groups.setdefault(name, []).append(i)

    e6 = {}
    table.section(f"E6: Hessian eigenvalues vs random directions ({model}), over seeds")
    for name, idx in groups.items():
        for key in ["lam_max", "lam_min", "rq_mean", "ratio"]:
            e6[f"{name}: {key}"] = mean_sd(z[key][idx])
            table.row(f"{name}: {key}", e6[f"{name}: {key}"])
        if not (z["lam_max_converged"][idx].all() and z["lam_min_converged"][idx].all()):
            table.note(f"   (some Lanczos runs for {name} did not fully converge)")
    table.summary[f"E6 {model}"] = e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()  # no options, but this gives a --help
    table = SummaryTable()
    batch_size(table)
    for model in MODELS:
        train_vs_val(table, model)
    for model in MODELS:
        symmetries(table, model)
    for model in MODELS:
        trajectories(table, model)
    alignment(table)
    for model in MODELS:
        hessians(table, model)
    table.write(RESULTS_DIR / "seeds")
    print("\n".join(table.lines))


if __name__ == "__main__":
    main()
