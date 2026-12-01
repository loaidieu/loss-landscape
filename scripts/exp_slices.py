"""E2 - 2-D slices of train and validation loss around several checkpoints of a run.

Every checkpoint uses the *same raw random draws* (same seed), normalized to that
checkpoint's own weights, and every panel uses the *same contour levels*. The grid
argmin of each panel is marked: for validation loss it is generally not at the
centre, i.e. the trained point is not a minimizer of validation loss in this plane.

  python scripts/exp_slices.py --run runs/X --ckpts 1 5 30 60 --tag X_slices
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from _common import ROOT, ckpt_label

from landscape import directions as D
from landscape import experiment as E
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--ckpts", type=int, nargs="+", required=True)
ap.add_argument("--norm", default="filter", choices=D.NORMALIZATIONS)
ap.add_argument("--one-d", default="zero", choices=D.ONE_D_POLICIES)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--range", type=float, default=1.0)
ap.add_argument("--n", type=int, default=31)
ap.add_argument("--vmax", type=float, default=None, help="top contour level (default: 2 x median)")
ap.add_argument("--tag", required=True)
a = ap.parse_args()

from pathlib import Path  # noqa: E402

run = Path(a.run)
cfg = E.read_config(run)
ev = E.eval_fn(cfg)
xs = np.linspace(-a.range, a.range, a.n)
out = ROOT / "results" / a.tag
grids = {}
for c in a.ckpts:
    cache = out / f"slice_ckpt{c}_{a.norm}_s{a.seed}_r{a.range}_n{a.n}.npz"
    if cache.exists():
        _, g = S.load_result(cache)
    else:
        p = E.load_checkpoint(run, c)
        sp = E.spec(cfg, p)
        d1, d2 = D.random_directions(p, sp, seed=a.seed, norm=a.norm, one_d=a.one_d)
        print(f"checkpoint {c}: cos(d1, d2) = {D.P.cosine(d1, d2):+.4f}")
        g = S.slice_2d(ev, p, d1, d2, xs, xs)
        S.save_result(cache, dict(run=str(run), ckpt=c, norm=a.norm, one_d=a.one_d, seed=a.seed), **g)
    grids[c] = g

allz = np.concatenate([np.ravel(grids[c][k]) for c in a.ckpts for k in ("train_loss", "val_loss")])
lo = max(float(allz.min()), 1e-4)
hi = a.vmax or float(2 * np.median(allz))
levels = np.geomspace(lo, hi, 18)
fig, axes = plt.subplots(len(a.ckpts), 2, figsize=(6.0, 2.7 * len(a.ckpts)), squeeze=False)
rows = []
for r, c in enumerate(a.ckpts):
    for col, k in enumerate(("train_loss", "val_loss")):
        ax = axes[r, col]
        Z = grids[c][k]
        PL.contour(ax, xs, xs, Z, levels=levels, log=True, label_every=3,
                   xlabel="α" if r == len(a.ckpts) - 1 else "", ylabel="β" if col == 0 else "")
        i, j = np.unravel_index(np.argmin(Z), Z.shape)
        ax.plot(xs[j], xs[i], "o", mfc="none", mec=PL.ORANGE, ms=6, mew=1.2, zorder=6)
        name = "train" if col == 0 else "validation"
        ax.set_title(f"{name}, {ckpt_label(cfg, c, run)}\ncentre {Z[a.n // 2, a.n // 2]:.3g} · "
                     f"min {Z.min():.3g} @ ({xs[j]:+.2f}, {xs[i]:+.2f})", fontsize=7.5)
        rows.append((c, name, Z[a.n // 2, a.n // 2], Z.min(), xs[j], xs[i]))
fig.suptitle(f"{run.name}: {a.norm}-normalized random plane (seed {a.seed}); "
             f"shared log contour levels {lo:.2g}–{hi:.2g}; + = checkpoint, ○ = grid argmin",
             fontsize=7.5, y=1.0)
fig.tight_layout()
PL.save(fig, out / f"slices_{a.norm}_s{a.seed}")
for row in rows:
    print("ckpt %4d %-10s centre %.4f  min %.4f at (%+.2f, %+.2f)" % row)
