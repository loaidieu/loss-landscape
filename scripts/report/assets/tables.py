"""LaTeX tables of the report (written to <report>/generated/*.tex).

    tab_symmetry.tex    E3-A: curvature ratio rescaled / original for each normalization
    tab_trainval.tex    E2b: train vs validation minima and curvature per checkpoint
    tab_sharpness.tex   E5: final MLPs of the batch-size comparison
"""
import numpy as np

from scripts.report.assets.context import PENDING

NORMALIZATIONS = ("none", "global", "layer", "filter")


def fmt_number(v, fmt):
    # print tiny values as a plain 0
    return "0" if abs(v) < 1e-12 else fmt.format(v)


def mean_pm_sd(x, fmt="{:.2g}", fmt_sd="{:.2g}"):
    # table cell "mean ± sd" with a small sd
    return f"{fmt_number(np.mean(x), fmt)}{{\\scriptsize$\\pm${fmt_number(np.std(x), fmt_sd)}}}"


def tabular(columns, header, rows):
    return (f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def symmetry_rows(assets, model, variants):
    meta, z = assets.load(f"{model}/E3_normalization/partA.npz", need_current_curvature=True)
    rows = []
    for variant_index, label in variants:
        if z is None:
            rows.append(f"{label} & " + " & ".join([PENDING] * 4) + r" \\")
            continue
        names = meta["variants"]
        cells = []
        for norm in NORMALIZATIONS:
            r = z[f"kappa|{norm}|{names[variant_index]}"].mean() / z[f"kappa|{norm}|{names[0]}"].mean()
            cells.append(r"\textbf{1}" if abs(r - 1) < 1e-6 else f"{r:.3g}")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    return rows


def symmetry_table(assets):
    rows = symmetry_rows(assets, assets.mlp, [(1, "MLP, uniform per-layer neuron rescale"),
                                              (2, "MLP, per-neuron rescale")])
    rows.append(r"\midrule")
    rows += symmetry_rows(assets, assets.tfm, [(1, "Transformer, per-dim.\\ $Q/K$ rescale"),
                                               (2, "Transformer, per-dim.\\ $V/O$ rescale")])
    header = "Function-preserving rescaling & none & global & layer & filter"
    assets.write_table("tab_symmetry.tex", tabular("lcccc", header, rows))


def train_vs_val_rows(assets, model, unit, name):
    meta, z = assets.load(f"{model}/E2b_trainval/trainval.npz", need_current_curvature=True)
    if z is None:
        return [f"{name} & " + " & ".join([PENDING] * 5) + r" \\"]
    alphas = z["alphas"]
    i0 = len(alphas) // 2
    rows = []
    for c in meta["ckpts"]:
        train, val = z[f"train|{c}"], z[f"val|{c}"]
        alpha_train = np.abs(alphas[np.argmin(train, axis=1)])
        alpha_val = np.abs(alphas[np.argmin(val, axis=1)])
        drop = 100 * (val[:, i0] - val.min(axis=1)) / val[:, i0]
        rows.append(f"{name}, {unit} {c} & {mean_pm_sd(alpha_train)} & {mean_pm_sd(alpha_val)} & "
                    f"{mean_pm_sd(drop)} & {mean_pm_sd(z[f'ktrain|{c}'], '{:.3g}')} & "
                    f"{mean_pm_sd(z[f'kval|{c}'], '{:.3g}')} \\\\")
    return rows


def train_vs_val_table(assets):
    rows = train_vs_val_rows(assets, assets.mlp, "epoch", "MLP")
    rows.append(r"\midrule")
    rows += train_vs_val_rows(assets, assets.tfm, "step", "Transf.")
    header = ("Checkpoint & $|\\alpha^*_{\\text{train}}|$ & $|\\alpha^*_{\\text{val}}|$ & val.\\ drop (\\%) & "
              "$\\kappa_{\\text{train}}$ & $\\kappa_{\\text{val}}$")
    assets.write_table("tab_trainval.tex", tabular("lccccc", header, rows))


def sharpness_table(assets):
    meta, z = assets.load(f"{assets.mlp}/E5_sharpness/sharpness.npz", need_current_curvature=True)
    if z is None or "steps" not in z:
        rows = [r"\multicolumn{8}{c}{" + PENDING + r"} \\"]
        if z is not None:
            assets.missing.append(f"results/{assets.mlp}/E5_sharpness/sharpness.npz (old format, rerun)")
    else:
        rows = []
        labels = meta["labels"]
        for i, label in enumerate(labels):
            if i > 0 and ("no-wd" in label) != ("no-wd" in labels[i - 1]):
                rows.append(r"\midrule")  # line between the wd and the no-wd runs
            rows.append(f"{label} & {int(z['steps'][i]):,} & {z['wnorm'][i]:.1f} & {z['train_loss'][i]:.4f} & "
                        f"{z['val_loss'][i]:.3f} & {100 * z['val_acc'][i]:.2f} & "
                        f"{z['k_none'][i]:.3g}{{\\scriptsize$\\pm${z['k_none_sd'][i]:.2g}}} & "
                        f"{z['k_filter'][i]:.3g}{{\\scriptsize$\\pm${z['k_filter_sd'][i]:.2g}}} \\\\")
    header = ("MLP & SGD steps & $\\|\\theta\\|$ & train loss & val.\\ loss & val.\\ acc.\\ (\\%) & "
              "$\\kappa$ raw & $\\kappa$ filter")
    assets.write_table("tab_sharpness.tex", tabular("lccccccc", header, rows))
