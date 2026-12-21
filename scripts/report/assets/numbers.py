"""Number macros used in the report text (\\mTrajEvrTwo, \\lbWdFilterRatio, ...).

Prefixes: m = MNIST MLP, t = transformer, tv = train vs validation (E2b),
sym = symmetry test (E3-A), lbWd / lbNowd = large-batch budget with / without weight decay.
"""
import csv

import numpy as np

from landscape.paths import RUNS_DIR


def argmin_alpha(alphas, L):
    # |alpha| of the minimum of every row of L (one row per direction)
    return np.abs(alphas[np.argmin(L, axis=1)])


def trajectory_numbers(assets):
    """E4: explained variance, residuals and coordinate ranges, for the MLP (m...) and transformer (t...)."""
    names = ["EvrOne", "EvrTwo", "Resid", "ResidLate", "RandRange", "PcaRange", "Walk"]
    folders = [("mTraj", f"{assets.mlp}/E4_trajectory_sb_wd"), ("tTraj", f"{assets.tfm}/E4_trajectory")]
    for prefix, rel_dir in folders:
        _, tr = assets.load(f"{rel_dir}/trajectory.npz")
        if tr is None:
            for name in names:
                assets.number(prefix + name, None)
            continue
        rel = tr["rel|PCA"][:-1]  # leave out the final checkpoint (it is the center)
        idxs = tr["idxs"][:-1]
        late = idxs >= tr["idxs"][-1] / 2
        assets.number(prefix + "EvrOne", tr["evr"][0], "{:.2f}")
        assets.number(prefix + "EvrTwo", tr["evr"][:2].sum(), "{:.2f}")
        assets.number(prefix + "Resid", np.median(rel), "{:.2f}")
        assets.number(prefix + "ResidLate", np.median(rel[late]), "{:.2f}")
        assets.number(prefix + "RandRange", np.ptp(tr["xy|random (filter-norm.)"], axis=0).max(), "{:.1g}")
        assets.number(prefix + "PcaRange", np.ptp(tr["xy|PCA"], axis=0).max(), "{:.0f}")
        assets.number(prefix + "Walk", tr["evr_walk"][:2].sum(), "{:.2f}")


def symmetry_numbers(assets):
    """E3-A: the per-neuron rescaling ratio without and with filter normalization (MLP)."""
    meta, z = assets.load(f"{assets.mlp}/E3_normalization/partA.npz", need_current_curvature=True)
    if z is None:
        assets.number("symNeuronNone", None)
        assets.number("symNeuronFilter", None)
        return
    v = meta["variants"]  # [original, uniform per-layer, per-neuron]
    for norm, name in [("none", "symNeuronNone"), ("filter", "symNeuronFilter")]:
        ratio = z[f"kappa|{norm}|{v[2]}"].mean() / z[f"kappa|{norm}|{v[0]}"].mean()
        assets.number(name, ratio, "{:.2g}")


def train_vs_val_numbers(assets):
    """E2b (MLP): where the training and validation minima are, and the curvature ratio."""
    names = ["tvTrainAlphaEarly", "tvTrainAlphaLast", "tvValAlphaLast", "tvValOff", "tvValDropLast",
             "tvKappaRatio"]
    meta, z = assets.load(f"{assets.mlp}/E2b_trainval/trainval.npz", need_current_curvature=True)
    if z is None:
        for name in names:
            assets.number(name, None)
        return

    alphas, ckpts = z["alphas"], meta["ckpts"]
    last = ckpts[-1]
    i0 = len(alphas) // 2  # alpha = 0
    early = np.concatenate([argmin_alpha(alphas, z[f"train|{c}"]) for c in ckpts[:-1]])
    val_last = z[f"val|{last}"]
    val_drop = 100 * np.mean((val_last[:, i0] - val_last.min(axis=1)) / val_last[:, i0])

    assets.number("tvTrainAlphaEarly", early.mean(), "{:.2g}")
    assets.number("tvTrainAlphaLast", argmin_alpha(alphas, z[f"train|{last}"]).mean(), "{:.1g}")
    assets.number("tvValAlphaLast", argmin_alpha(alphas, val_last).mean(), "{:.2g}")
    assets.number("tvValOff", int((argmin_alpha(alphas, val_last) > 0).sum()), "{:d}")
    assets.number("tvValDropLast", val_drop, "{:.1f}")
    assets.number("tvKappaRatio", z[f"kval|{last}"].mean() / z[f"ktrain|{last}"].mean(), "{:.1f}")


BUDGET_NAMES = ["Epochs", "Steps", "SbSteps", "TrainRatio", "TrainRatioThirty", "Wnorm", "WnormThirty", "SbWnorm",
                "ValLoss", "SbValLoss", "ValAcc", "SbValAcc", "RawRatio", "FilterRatio", "RawRatioThirty",
                "FilterRatioThirty"]


def budget_numbers(assets):
    """E5b: the matched large-batch run vs the batch-64 run, and the 30-epoch run ("Thirty")."""
    _, zb = assets.load(f"{assets.mlp}/E5b_lb_budget/budget.npz", need_current_curvature=True)
    for group, prefix in [("wd", "lbWd"), ("no-wd", "lbNowd")]:
        if zb is None:
            for name in BUDGET_NAMES:
                assets.number(prefix + name, None)
            continue

        epochs = zb[group + "|epochs"]
        m = int(zb[group + "|matched"])  # the matched-loss run
        i30 = int(np.argmin(epochs))     # the equal-epoch run (30 epochs)

        def small(key):
            return float(zb[group + "|sb_" + key])

        def large(key, i=m):
            return float(zb[group + "|" + key][i])

        def put(name, value, fmt):
            assets.number(prefix + name, value, fmt)

        put("Epochs", int(epochs[m]), "{:d}")
        put("Steps", int(zb[group + "|steps"][m]), "{:,}")
        put("SbSteps", int(zb[group + "|sb_steps"]), "{:,}")
        put("TrainRatio", large("train_loss") / small("train_loss"), "{:.2f}")
        put("TrainRatioThirty", large("train_loss", i30) / small("train_loss"), "{:.2g}")
        put("Wnorm", large("wnorm"), "{:.1f}")
        put("WnormThirty", large("wnorm", i30), "{:.1f}")
        put("SbWnorm", small("wnorm"), "{:.1f}")
        put("ValLoss", large("val_loss"), "{:.3f}")
        put("SbValLoss", small("val_loss"), "{:.3f}")
        put("ValAcc", 100 * large("val_acc"), "{:.2f}")
        put("SbValAcc", 100 * small("val_acc"), "{:.2f}")
        put("RawRatio", large("k_none") / small("k_none"), "{:.2g}")
        put("FilterRatio", large("k_filter") / small("k_filter"), "{:.2g}")
        put("RawRatioThirty", large("k_none", i30) / small("k_none"), "{:.2g}")
        put("FilterRatioThirty", large("k_filter", i30) / small("k_filter"), "{:.2g}")


def interpolation_numbers(assets):
    """E1 / X1: end losses, the highest loss on [0, 1], the barrier and the lowest accuracy."""
    files = [("mSbLb", f"{assets.mlp}/E1_sb_lb_nowd/interp.npz"),
             ("mMatchNowd", f"{assets.mlp}/E1_sb_lbmatched_nowd/interp.npz"),
             ("mMatchWd", f"{assets.mlp}/E1_sb_lbmatched_wd/interp.npz"),
             ("mX", f"{assets.mlp}/X1_seed0_seed1/interp.npz"),
             ("tInit", f"{assets.tfm}/E1_init_to_final/interp.npz")]
    for prefix, rel in files:
        _, z = assets.load(rel)
        if z is None:
            for name in ["A", "B", "Max", "Barrier", "AccMin"]:
                assets.number(prefix + name, None)
            continue
        alphas = z["alphas"]
        i0 = np.argmin(np.abs(alphas))      # alpha = 0
        i1 = np.argmin(np.abs(alphas - 1))  # alpha = 1
        train = z["train_loss"]
        segment = train[i0:i1 + 1]
        assets.number(prefix + "A", train[i0], "{:.3g}")
        assets.number(prefix + "B", train[i1], "{:.3g}")
        assets.number(prefix + "Max", segment.max(), "{:.3g}")
        assets.number(prefix + "Barrier", segment.max() - max(train[i0], train[i1]), "{:.3g}")
        assets.number(prefix + "AccMin", 100 * z["val_acc"][i0:i1 + 1].min(), "{:.1f}")


def final_accuracy(assets):
    """Validation accuracy of the main MLP run (last row of its training log)."""
    log = RUNS_DIR / f"{assets.mlp}_mlp_sb_wd" / "log.csv"
    if not log.exists():
        assets.number("mValAcc", None)
        assets.missing.append(f"runs/{assets.mlp}_mlp_sb_wd/log.csv")
        return
    with open(log) as f:
        last = list(csv.DictReader(f))[-1]
    assets.number("mValAcc", 100 * float(last["val_acc"]), "{:.2f}")
