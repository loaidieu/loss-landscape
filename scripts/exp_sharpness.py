"""E5 - Paper Fig. 2 vs Fig. 3 claim: small vs large batch, with / without weight decay.

For each final model, report the weight norm and the mean directional curvature
d^T H d over K random directions under 'none' (raw, scale-dependent) and
'filter' normalization, next to validation loss / accuracy. The paper's claim:
raw sharpness orderings flip with weight decay (they track weight norm), while
filter-normalized sharpness tracks generalization.

  python scripts/exp_sharpness.py --runs runs/A runs/B ... --labels ... --tag T
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from _common import ROOT

from landscape import directions as D
from landscape import experiment as E
from landscape import hessian as Hs
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--labels", nargs="+", required=True)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--tag", required=True)
a = ap.parse_args()

rows = []
for run, lab in zip(a.runs, a.labels):
    cfg = E.read_config(run)
    p = E.load_checkpoint(run)
    sp = E.spec(cfg, p)
    g = E.grad_fn(cfg)
    r = E.eval_fn(cfg)(p)
    kap = {}
    for norm in ("none", "filter"):
        kap[norm] = np.array([Hs.directional_curvature(g, p, D.random_directions(p, sp, seed=s, n=1, norm=norm)[0])
                              for s in range(a.k)])
    rows.append(dict(label=lab, wnorm=E.weight_norm(p, sp), **r,
                     k_none=kap["none"].mean(), k_none_sd=kap["none"].std(),
                     k_filter=kap["filter"].mean(), k_filter_sd=kap["filter"].std()))
    print(f"{lab:24s} |w|={rows[-1]['wnorm']:6.2f}  val_loss={r['val_loss']:.4f} val_acc={100 * r['val_acc']:.2f}%  "
          f"train_loss={r['train_loss']:.4f}  κ_none={kap['none'].mean():.4g}±{kap['none'].std():.2g}  "
          f"κ_filter={kap['filter'].mean():.4g}±{kap['filter'].std():.2g}")
out = ROOT / "results" / a.tag
S.save_result(out / "sharpness.npz", dict(runs=a.runs, labels=a.labels, k=a.k, hvp_eps=Hs.DEFAULT_REL_EPS),
              **{k: np.array([r[k] for r in rows]) for k in rows[0] if k != "label"})

fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
x = np.arange(len(rows))
for ax, key, title in ((axes[0], "k_none", "raw directions: κ = dᵀHd"),
                       (axes[1], "k_filter", "filter-normalized: κ = dᵀHd"),
                       (axes[2], "val_loss", "validation loss")):
    vals = [r[key] for r in rows]
    err = [r[key + "_sd"] / np.sqrt(a.k) for r in rows] if key != "val_loss" else None
    ax.bar(x, vals, yerr=err, color=[PL.BLUE if "wd" in r["label"] and "no" not in r["label"] else PL.ORANGE
                                     for r in rows], width=0.6, capsize=2, error_kw=dict(lw=0.8))
    ax.set_xticks(x, [r["label"] for r in rows], rotation=20, ha="right", fontsize=7)
    ax.set_title(title, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
fig.suptitle(f"Final models; κ = mean over {a.k} random directions (± s.e.).  blue = weight decay, orange = none",
             fontsize=8.5, y=1.04)
fig.tight_layout()
PL.save(fig, out / "sharpness")
