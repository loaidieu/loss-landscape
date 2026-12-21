"""E4: training paths on random planes vs planes taken from the path itself (PCA).

Projects every checkpoint of a run onto three planes through the final point:
    (a) the PCA plane of {theta_i - theta_final}   (Li et al. Sec. 7)
    (b) a random filter-normalized plane            (shows why random planes don't work)
    (c) [init -> final] x random                    (Goodfellow-style)
and checks how much we can trust each picture:
    - how much of each checkpoint's displacement lies outside the plane
    - the true loss of each checkpoint vs the contour value under its projection
    - the PCA spectrum vs that of a random walk with the same length (Antognini &
      Sohl-Dickstein 2018): a high explained variance alone doesn't mean the path is
      low dimensional

Saves results/<tag>/pca_grid_n<n>.npz (cached loss surface on the PCA plane),
trajectory.npz, trajectory_planes.png/.pdf and trajectory_faithfulness.png/.pdf.

    python3 -m scripts.experiments.trajectory --run runs/mnist_mlp_sb_wd --tag mnist/E4_trajectory_sb_wd
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from landscape import directions as D
from landscape import params as P
from landscape import plotting as PL
from landscape import runs, surfaces, tasks
from landscape.results import load_result, results_dir, save_result

PLANES = ("PCA", "random (filter-norm.)", "init→final × random")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    parser.add_argument("--n", type=int, default=31, help="grid points per axis of the PCA-plane surface")
    parser.add_argument("--margin", type=float, default=0.25, help="extra room around the path (fraction)")
    parser.add_argument("--one-d", default="zero", choices=D.ONE_D_OPTIONS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the random directions")
    return parser.parse_args()


def make_planes(path, final, spec, args):
    # the three pairs of directions, and the PCA explained variance ratios
    pca, evr = D.pca_directions(path, final, spec, n_components=2, one_d=args.one_d)
    rnd = D.random_directions(final, spec, seed=args.seed, norm="filter", one_d=args.one_d)
    init_dir = P.sub(path[0], final)  # init - final, so alpha = 1 is the initialization
    if args.one_d == "zero":
        init_dir = D.mask_1d(init_dir, spec)

    print(f"explained variance of the first PCs: {np.round(evr[:5], 4)}  (PC1 + PC2 = {evr[:2].sum():.3f})")
    print(f"cos(PC1, init - final) = {P.cosine(pca[0], init_dir):+.3f}, "
          f"cos(random 1, init - final) = {P.cosine(rnd[0], init_dir):+.5f}")
    planes = {PLANES[0]: pca, PLANES[1]: rnd, PLANES[2]: [init_dir, rnd[0]]}
    return planes, evr


def pca_surface(cfg, final, pca, xy, args, out):
    # loss on a grid that covers the projected path in the PCA plane (cached)
    cache = out / f"pca_grid_n{args.n}.npz"
    if cache.exists():
        return load_result(cache)[1]
    lo, hi = xy.min(0), xy.max(0)
    pad = args.margin * (hi - lo)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], args.n)
    ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], args.n)
    grid = surfaces.slice_2d(tasks.eval_fn(cfg), final, pca[0], pca[1], xs, ys)
    save_result(cache, dict(run=str(args.run), one_d=args.one_d), xs=xs, ys=ys, **grid)
    return dict(grid, xs=xs, ys=ys)


def random_walk_spectrum(n_steps, n_dims):
    # PCA explained variance of a Gaussian random walk (the control)
    walk = np.cumsum(np.random.default_rng(0).standard_normal((n_steps, n_dims)), axis=0)
    W = walk[:-1] - walk[-1]
    W = W - W.mean(0)
    s = np.linalg.svd(W, compute_uv=False)
    return s ** 2 / np.sum(s ** 2)


def plot_planes(run, idxs, unit, grid, evr, proj, out):
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.3))

    # (a) PCA plane with the loss contours
    ax = axes[0]
    xs, ys, Z = grid["xs"], grid["ys"], grid["train_loss"]
    levels = np.geomspace(max(Z.min(), 1e-4), np.quantile(Z, 0.95), 16)
    PL.contour(ax, xs, ys, Z, levels=levels, log=True, label_every=4, center=False,
               xlabel=f"PC1 ({100 * evr[0]:.1f}% var.)", ylabel=f"PC2 ({100 * evr[1]:.1f}% var.)")
    ax.set_aspect("auto")
    marks = [(0, f"{unit} {idxs[0]}")] + [(i, f"{idxs[i]}") for i in (len(idxs) // 10, len(idxs) // 4)]
    PL.trajectory(ax, proj["PCA"][0], annotate=marks)
    ax.set_title("(a) PCA plane, train-loss contours", fontsize=8.5)

    # (b), (c) the other two planes, only the path
    for ax, name, letter in [(axes[1], PLANES[1], "b"), (axes[2], PLANES[2], "c")]:
        PL.trajectory(ax, proj[name][0], color=PL.ORANGE)
        ax.set_title(f"({letter}) {name} plane", fontsize=8.5)
        ax.set_xlabel("coordinate on direction 1")
        ax.set_ylabel("coordinate on direction 2")
        ax.ticklabel_format(style="sci", scilimits=(-2, 3), axis="both")

    fig.suptitle(f"{run.name}: the same {len(idxs)} checkpoints projected onto three planes through the final "
                 f"point (●  = init, ★ = final)", fontsize=8.5, y=1.02)
    fig.tight_layout()
    PL.save(fig, out / "trajectory_planes")


def plot_faithfulness(run, idxs, unit, log, proj, surf_at, evr, evr_walk, out):
    x_log = log["epoch"] if unit == "epoch" else log["step"]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 2.9))

    # (a) how much of each displacement is outside the plane (the final point is the center, skip it)
    ax = axes[0]
    for (name, (_, rel)), color in zip(proj.items(), [PL.BLUE, PL.ORANGE, PL.AQUA]):
        ax.plot(idxs[:-1], rel[:-1], color=color, label=name)
    ax.set_xlabel(unit)
    ax.set_ylabel("relative residual")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) part of θᵢ − θ* outside the plane", fontsize=8.5)
    ax.legend(fontsize=7)

    # (b) true loss vs what the contour plot says
    ax = axes[1]
    ax.plot(x_log, log["train_loss"], color=PL.BLUE, label="true train loss of checkpoint")
    ax.plot(idxs, surf_at["train_loss"], color=PL.BLUE, ls="--", label="surface value at projection")
    ax.plot(x_log, log["val_loss"], color=PL.ORANGE, label="true val loss of checkpoint")
    ax.plot(idxs, surf_at["val_loss"], color=PL.ORANGE, ls="--", label="surface value at projection")
    ax.set_yscale("log")
    ax.set_xlabel(unit)
    ax.set_ylabel("loss")
    ax.set_title("(b) is the contour under a point its loss?", fontsize=8.5)
    ax.legend(fontsize=6.5)

    # (c) PCA spectrum vs the random walk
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


def main():
    args = parse_args()
    run = Path(args.run)
    cfg = runs.read_config(run)
    out = results_dir(args.tag)
    unit = "epoch" if cfg["model"] == "mlp" else "step"

    ckpts = runs.checkpoints(run)
    idxs = np.array([i for i, _ in ckpts])
    path = [runs.load_params(p)[0] for _, p in ckpts]
    final = path[-1]
    spec = tasks.spec(cfg, final)

    planes, evr = make_planes(path, final, spec, args)
    proj = {}  # plane name -> (coordinates, relative residuals)
    for name, dirs in planes.items():
        proj[name] = D.project(path, final, dirs)
        xy, rel = proj[name]
        print(f"  {name:24s} median relative residual {np.median(rel[:-1]):.3f}  "
              f"(max {rel[:-1].max():.3f}); coordinate range {np.ptp(xy, 0)}")

    # the contour value under each projected checkpoint (interpolated on the grid)
    grid = pca_surface(cfg, final, planes["PCA"], proj["PCA"][0], args, out)
    surf_at = {}
    for key in ["train_loss", "val_loss"]:
        f = RegularGridInterpolator((grid["ys"], grid["xs"]), grid[key])
        surf_at[key] = f(proj["PCA"][0][:, ::-1])  # the interpolator wants (y, x)

    n_params = P.num_params(final)
    evr_walk = random_walk_spectrum(len(path), n_params)
    print(f"random walk ({len(path)} steps, {n_params} dims): PC1 + PC2 = {evr_walk[:2].sum():.3f}")

    log = runs.read_log(run)
    plot_planes(run, idxs, unit, grid, evr, proj, out)
    plot_faithfulness(run, idxs, unit, log, proj, surf_at, evr, evr_walk, out)

    arrays = dict(idxs=idxs, evr=evr, evr_walk=evr_walk)
    for name, (xy, rel) in proj.items():
        arrays["xy|" + name] = xy
    for name, (xy, rel) in proj.items():
        arrays["rel|" + name] = rel
    arrays["surf_train"] = surf_at["train_loss"]
    arrays["surf_val"] = surf_at["val_loss"]
    save_result(out / "trajectory.npz", dict(run=str(run)), **arrays)

    gap = np.abs(surf_at["train_loss"] - log["train_loss"]) / log["train_loss"]
    print(f"surface vs true train loss along the path: median relative gap {np.median(gap):.2f}, "
          f"max {gap.max():.2f}")


if __name__ == "__main__":
    main()
