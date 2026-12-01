"""E2b - Train vs validation loss around checkpoints, over K independent random directions.

E2 draws one random plane, so its "validation minimum is off-centre" observation is
a single sample. Here, for every checkpoint and for K independent filter-normalized
random directions d_k, we evaluate fine 1-D slices of train and validation loss,
    f(alpha) = L(theta_c + alpha d_k),  alpha in [-r, r],
and the exact directional curvatures d^T H_train d and d^T H_val d (Hessian-vector
products from gradients). Reported per checkpoint as mean +- sd over the K directions:
  |alpha*|  location of the slice minimum (0 = the checkpoint is the minimum),
  drop      L(0) - min_alpha L(alpha), as a % of L(0) (how much lower the minimum is),
  kappa     curvature at the checkpoint (train vs validation).

  python scripts/exp_trainval.py --run runs/X --ckpts 1 5 15 30 --tag mnist/E2b_trainval
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _common import ROOT, ckpt_label

from landscape import directions as D
from landscape import experiment as E
from landscape import hessian as Hs
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--ckpts", type=int, nargs="+", required=True)
ap.add_argument("--k", type=int, default=5, help="independent random directions per checkpoint")
ap.add_argument("--range", type=float, default=0.5)
ap.add_argument("--n", type=int, default=41)
ap.add_argument("--tag", required=True)
a = ap.parse_args()

run = Path(a.run)
cfg = E.read_config(run)
ev = E.eval_fn(cfg)
g_tr, g_va = E.grad_fn(cfg, "train"), E.grad_fn(cfg, "val")
alphas = np.linspace(-a.range, a.range, a.n)
i0 = a.n // 2
out = ROOT / "results" / a.tag
cache = out / "trainval.npz"
res = {}
meta = S.load_result(cache)[0] if cache.exists() else {}
if meta.get("ckpts") == a.ckpts and meta.get("k") == a.k and meta.get("hvp_eps") == Hs.DEFAULT_REL_EPS:
    _, z = S.load_result(cache)
    res = dict(z)
else:
    for c in a.ckpts:
        p = E.load_checkpoint(run, c)
        sp = E.spec(cfg, p)
        tr, va, kt, kv = [], [], [], []
        for s in range(a.k):
            (d,) = D.random_directions(p, sp, seed=s, n=1, norm="filter")
            r = S.slice_1d(ev, p, d, alphas)
            tr.append(r["train_loss"])
            va.append(r["val_loss"])
            kt.append(Hs.directional_curvature(g_tr, p, d))
            kv.append(Hs.directional_curvature(g_va, p, d))
        res[f"train|{c}"], res[f"val|{c}"] = np.array(tr), np.array(va)
        res[f"ktrain|{c}"], res[f"kval|{c}"] = np.array(kt), np.array(kv)
        print(f"  checkpoint {c} done", flush=True)
    S.save_result(cache, dict(run=str(run), ckpts=a.ckpts, k=a.k, range=a.range, n=a.n,
                              hvp_eps=Hs.DEFAULT_REL_EPS), alphas=alphas, **res)


def summary(c):
    rows = {}
    for which in ("train", "val"):
        L = res[f"{which}|{c}"]
        amin = np.abs(alphas[np.argmin(L, axis=1)])
        drop = 100 * (L[:, i0] - L.min(axis=1)) / L[:, i0]
        rows[which] = dict(alpha=amin, drop=drop, kappa=res[f"k{which}|{c}"], centre=L[:, i0])
    return rows


lines = []
for c in a.ckpts:
    sm = summary(c)
    for which in ("train", "val"):
        r = sm[which]
        line = (f"{ckpt_label(cfg, c, run):10s} {which:5s} L(0)={r['centre'][0]:.4f}  "
                f"|alpha*|={r['alpha'].mean():.3f}±{r['alpha'].std():.3f}  "
                f"drop={r['drop'].mean():.2f}±{r['drop'].std():.2f}%  "
                f"kappa={r['kappa'].mean():.4g}±{r['kappa'].std():.2g}")
        lines.append(line)
        print(line)
(out / "summary.txt").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(1, len(a.ckpts), figsize=(2.4 * len(a.ckpts), 2.4), sharey=False)
for ax, c in zip(np.atleast_1d(axes), a.ckpts):
    for which, col in (("train", PL.BLUE), ("val", PL.ORANGE)):
        L = res[f"{which}|{c}"]
        for k, row in enumerate(L):
            ax.plot(alphas, row - row[i0], color=col, lw=1.0, alpha=0.8,
                    label=("train" if which == "train" else "validation") if k == 0 else None)
            j = np.argmin(row)
            ax.plot(alphas[j], row[j] - row[i0], "o", color=col, ms=3)
    ax.axhline(0, color=PL.INK2, lw=0.6)
    ax.set_title(ckpt_label(cfg, c, run), fontsize=8.5)
    ax.set_xlabel("α")
np.atleast_1d(axes)[0].set_ylabel("L(α) − L(0)")
np.atleast_1d(axes)[0].legend(fontsize=7)
fig.suptitle(f"{run.name}: {a.k} filter-normalized random directions per checkpoint (● = slice minimum)",
             fontsize=8.5, y=1.03)
fig.tight_layout()
PL.save(fig, out / "trainval")
