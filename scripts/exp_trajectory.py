"""E4 - Training trajectories: random directions vs directions from the trajectory.

Projects every checkpoint of a run onto three planes through the final point:
  (a) PCA plane of {theta_i - theta_final}  (Li et al. Sec. 7; orthonormal, units = ||.||_2)
  (b) a random filter-normalized plane     (shows why random planes fail)
  (c) [init -> final] x random              (Goodfellow-style)
and reports how faithful each projection is:
  * relative residual ||x_i - proj(x_i)|| / ||x_i - centre|| per checkpoint;
  * true loss of each checkpoint vs. the surface value under its projected point.
Also compares the PCA spectrum with a random-walk baseline (Antognini &
Sohl-Dickstein 2018): high explained variance alone does not prove the path is
low-dimensional.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from _common import ROOT
from scipy.interpolate import RegularGridInterpolator

from landscape import directions as D
from landscape import experiment as E
from landscape import params as P
from landscape import plotting as PL
from landscape import surfaces as S

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--n", type=int, default=31)
ap.add_argument("--margin", type=float, default=0.25)
ap.add_argument("--one-d", default="zero", choices=D.ONE_D_POLICIES)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

from pathlib import Path  # noqa: E402

run = Path(a.run)
cfg = E.read_config(run)
cks = E.checkpoints(run)
idxs = np.array([i for i, _ in cks])
traj = [P.load(p)[0] for _, p in cks]
centre = traj[-1]
sp = E.spec(cfg, centre)
out = ROOT / "results" / a.tag
log = E.read_log(run)
unit = "epoch" if cfg["model"] == "mlp" else "step"
xval = log["epoch"] if cfg["model"] == "mlp" else log["step"]

# ------------------------------------------------------------- directions
pca, evr, _ = D.pca_directions(traj, centre, sp, n_components=2, one_d=a.one_d)
rnd = D.random_directions(centre, sp, seed=a.seed, norm="filter", one_d=a.one_d)
g_dir = P.sub(traj[0], centre)  # init - final, so alpha = 1 is the initialization
g_dir = D.mask_1d(g_dir, sp) if a.one_d == "zero" else g_dir
planes = {"PCA": pca, "random (filter-norm.)": rnd, "init→final × random": [g_dir, rnd[0]]}
proj = {name: D.project(traj, centre, dirs) for name, dirs in planes.items()}
print(f"explained variance of first PCs: {np.round(evr[:5], 4)}  (PC1+PC2 = {evr[:2].sum():.3f})")
print(f"cos(PC1, init-final) = {P.cosine(pca[0], g_dir):+.3f}; "
      f"cos(random1, init-final) = {P.cosine(rnd[0], g_dir):+.5f}")
for name, (xy, rel) in proj.items():
    print(f"  {name:24s} median relative residual {np.median(rel[:-1]):.3f}  "
          f"(max {rel[:-1].max():.3f}); coordinate range {np.ptp(xy, 0)}")

# ------------------------------------------------------------- surface on the PCA plane
xy = proj["PCA"][0]
lo, hi = xy.min(0), xy.max(0)
pad = a.margin * (hi - lo)
xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], a.n)
ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], a.n)
cache = out / f"pca_grid_n{a.n}.npz"
if cache.exists():
    _, grid = S.load_result(cache)
else:
    grid = S.slice_2d(E.eval_fn(cfg), centre, pca[0], pca[1], xs, ys)
    S.save_result(cache, dict(run=str(run), one_d=a.one_d), xs=xs, ys=ys, **grid)
    grid = dict(grid, xs=xs, ys=ys)
xs, ys = grid["xs"], grid["ys"]
interp = {k: RegularGridInterpolator((ys, xs), grid[k]) for k in ("train_loss", "val_loss")}
surf_at = {k: f(xy[:, ::-1]) for k, f in interp.items()}

# ------------------------------------------------------------- random-walk baseline
rng = np.random.default_rng(0)
n_par = P.num_params(centre)
walk = np.cumsum(rng.standard_normal((len(traj), n_par)), axis=0)
W = walk[:-1] - walk[-1]
W = W - W.mean(0)
s = np.linalg.svd(W, compute_uv=False)
evr_walk = s ** 2 / np.sum(s ** 2)
print(f"random walk ({len(traj)} steps, {n_par} dims): PC1+PC2 = {evr_walk[:2].sum():.3f}")

# ------------------------------------------------------------- figure 1: three projections
fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.3))
ax = axes[0]
Z = grid["train_loss"]
PL.contour(ax, xs, ys, Z, levels=np.geomspace(max(Z.min(), 1e-4), np.quantile(Z, 0.95), 16), log=True,
           label_every=4, center=False, xlabel=f"PC1 ({100 * evr[0]:.1f}% var.)",
           ylabel=f"PC2 ({100 * evr[1]:.1f}% var.)")
ax.set_aspect("auto")
marks = [(0, f"{unit} {idxs[0]}")] + [(i, f"{idxs[i]}") for i in (len(idxs) // 10, len(idxs) // 4)]
PL.trajectory(ax, xy, annotate=marks)
ax.set_title("(a) PCA plane, train-loss contours", fontsize=8.5)
for ax, name, letter in ((axes[1], "random (filter-norm.)", "b"), (axes[2], "init→final × random", "c")):
    c = proj[name][0]
    PL.trajectory(ax, c, color=PL.ORANGE)
    ax.set_title(f"({letter}) {name} plane", fontsize=8.5)
    ax.set_xlabel("coordinate on direction 1")
    ax.set_ylabel("coordinate on direction 2")
    ax.ticklabel_format(style="sci", scilimits=(-2, 3), axis="both")
fig.suptitle(f"{run.name}: the same {len(traj)} checkpoints projected onto three planes through the final point "
             f"(●  = init, ★ = final)", fontsize=8.5, y=1.02)
fig.tight_layout()
PL.save(fig, out / "trajectory_planes")

# ------------------------------------------------------------- figure 2: faithfulness
fig, axes = plt.subplots(1, 3, figsize=(10.0, 2.9))
ax = axes[0]
for (name, (c, rel)), col in zip(proj.items(), (PL.BLUE, PL.ORANGE, PL.AQUA)):
    ax.plot(idxs[:-1], rel[:-1], color=col, label=name)
ax.set_xlabel(unit)
ax.set_ylabel("relative residual")
ax.set_ylim(0, 1.05)
ax.set_title("(a) part of θᵢ − θ* outside the plane", fontsize=8.5)
ax.legend(fontsize=7)
ax = axes[1]
ax.plot(xval, log["train_loss"], color=PL.BLUE, label="true train loss of checkpoint")
ax.plot(idxs, surf_at["train_loss"], color=PL.BLUE, ls="--", label="surface value at projection")
ax.plot(xval, log["val_loss"], color=PL.ORANGE, label="true val loss of checkpoint")
ax.plot(idxs, surf_at["val_loss"], color=PL.ORANGE, ls="--", label="surface value at projection")
ax.set_yscale("log")
ax.set_xlabel(unit)
ax.set_ylabel("loss")
ax.set_title("(b) is the contour under a point its loss?", fontsize=8.5)
ax.legend(fontsize=6.5)
ax = axes[2]
k = np.arange(1, 11)
ax.plot(k, np.cumsum(evr[:10]), "o-", color=PL.BLUE, ms=4, label="training trajectory")
ax.plot(k, np.cumsum(evr_walk[:10]), "s--", color=PL.INK2, ms=4, label="random walk (same n, steps)")
ax.set_xlabel("number of principal components")
ax.set_ylabel("cumulative explained var.")
ax.set_ylim(0, 1.02)
ax.set_title("(c) PCA spectrum vs. random-walk control", fontsize=8.5)
ax.legend(fontsize=7)
fig.suptitle(f"{run.name}: how much of the trajectory does a 2-D plot show?", fontsize=8.5, y=1.02)
fig.tight_layout()
PL.save(fig, out / "trajectory_faithfulness")
S.save_result(out / "trajectory.npz", dict(run=str(run)), idxs=idxs, evr=evr, evr_walk=evr_walk,
              **{f"xy|{n}": v[0] for n, v in proj.items()}, **{f"rel|{n}": v[1] for n, v in proj.items()},
              surf_train=surf_at["train_loss"], surf_val=surf_at["val_loss"])
gap = np.abs(surf_at["train_loss"] - log["train_loss"]) / log["train_loss"]
print(f"surface vs true train loss along path: median rel. gap {np.median(gap):.2f}, max {gap.max():.2f}")
