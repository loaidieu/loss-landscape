"""E1 - 1-D linear interpolation  L((1 - a) theta_A + a theta_B)  (Goodfellow et al.).

Typical uses
  init -> final:        --a runs/X@0 --b runs/X
  checkpoint -> final:  --a runs/X@5 --b runs/X
  small vs large batch: --a runs/SB --b runs/LB          (paper Fig. 2 a, d)
"""
import argparse

import numpy as np
from _common import ROOT, ckpt_label, load_ref

from landscape import experiment as E
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--label-a", default=None)
ap.add_argument("--label-b", default=None)
ap.add_argument("--range", type=float, nargs=2, default=[-0.5, 1.5])
ap.add_argument("--n", type=int, default=41)
ap.add_argument("--tag", required=True)
ap.add_argument("--ylim", type=float, nargs=2, default=None)
a = ap.parse_args()

cfg_a, pa, run_a, ia = load_ref(a.a)
cfg_b, pb, run_b, ib = load_ref(a.b)
ev = E.eval_fn(cfg_a)  # both models are evaluated on run A's fixed evaluation subsets
alphas = np.linspace(*a.range, a.n)
r = S.interpolate(ev, pa, pb, alphas)
la = a.label_a or f"{run_a.name} ({ckpt_label(cfg_a, ia, run_a)})"
lb = a.label_b or f"{run_b.name} ({ckpt_label(cfg_b, ib, run_b)})"
out = ROOT / "results" / a.tag
S.save_result(out / "interp.npz", dict(a=a.a, b=a.b, label_a=la, label_b=lb), alphas=alphas, **r)
fig, _ = PL.curves_1d(alphas, [("train", PL.BLUE, "-", r["train_loss"], r["train_acc"]),
                               ("validation", PL.ORANGE, "--", r["val_loss"], r["val_acc"])],
                      xlabel=f"α   (0 = {la},  1 = {lb})", loss_ylim=a.ylim)
PL.save(fig, out / "interp")
i0, i1 = np.argmin(np.abs(alphas)), np.argmin(np.abs(alphas - 1))
print(f"[{a.tag}] L_train(0)={r['train_loss'][i0]:.4f} L_train(1)={r['train_loss'][i1]:.4f} "
      f"max L_train on [0,1]={r['train_loss'][i0:i1 + 1].max():.4f}; "
      f"L_val(0)={r['val_loss'][i0]:.4f} L_val(1)={r['val_loss'][i1]:.4f} "
      f"max L_val on [0,1]={r['val_loss'][i0:i1 + 1].max():.4f}")
