"""E6: do random directions see the sharp part of the Hessian?

For each checkpoint we compare
    - the largest and smallest Hessian eigenvalue of the training loss (Lanczos), with
    - the curvature a random direction sees, d^T H d / ||d||^2 for raw Gaussian
      directions (biases and layer norm left out, like in the slices). Its mean is an
      estimate of trace(H) / n.
The ratio largest eigenvalue / random-direction curvature says how much sharper the
sharpest direction is than anything a random slice can show.

Saves results/<tag>/hessian.npz and hessian.png/.pdf. The eigenvalues take minutes per
model, so --replot only redraws the figure from hessian.npz.

Labels can end in "|<seed>" so that the seed summary can group them:
    python3 -m scripts.experiments.hessian_spectrum --refs runs/tfm_L2_d64@250 runs/tfm_L2_d64@3000 \\
        --labels "step 250|0" "step 3000|0" --tag transformer/E6_hessian_seed0
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from landscape import directions as D
from landscape import hessian
from landscape import params as P
from landscape import plotting as PL
from landscape import tasks
from landscape.results import load_result, results_dir, save_result
from scripts.common import load_ref

KEYS = ("lam_max", "lam_min", "rq_mean", "rq_sd", "ratio", "neg_ratio", "n_hvp", "lam_max_converged",
        "lam_min_converged")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refs", nargs="+", required=True, help="run[@checkpoint] (default: last checkpoint)")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--k", type=int, default=10, help="random directions for the curvature")
    parser.add_argument("--tol", type=float, default=1e-2, help="Lanczos tolerance")
    parser.add_argument("--maxiter", type=int, default=100, help="Lanczos restarts")
    parser.add_argument("--tag", required=True, help="output folder is results/<tag>/")
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    args = parser.parse_args()
    if len(args.refs) != len(args.labels):
        parser.error("give one label per checkpoint")
    return args


def measure(ref, k, tol, maxiter):
    # extreme eigenvalues and random-direction curvature of one checkpoint
    cfg, params, _, _ = load_ref(ref)
    grad_fn = tasks.grad_fn(cfg)
    spec = tasks.spec(cfg, params)
    out = hessian.extreme_eigenvalues(grad_fn, params, tol=tol, maxiter=maxiter)

    rq = []  # Rayleigh quotients d^T H d / d^T d
    for seed in range(k):
        d = D.random_directions(params, spec, seed=seed, n=1, norm="none")[0]
        rq.append(hessian.directional_curvature(grad_fn, params, d) / P.dot(d, d))
    rq = np.array(rq)

    out["rq_mean"] = float(rq.mean())
    out["rq_sd"] = float(rq.std())
    out["ratio"] = out["lam_max"] / rq.mean()
    out["neg_ratio"] = abs(out["lam_min"]) / out["lam_max"]
    return out


def plot(rows, out):
    fig, ax = plt.subplots(figsize=(max(3.2, 0.75 * len(rows) + 1.2), 2.6))
    x = np.arange(len(rows))
    ax.scatter(x, [r["lam_max"] for r in rows], color=PL.BLUE, s=26, zorder=3, label="largest eigenvalue")
    ax.errorbar(x, [r["rq_mean"] for r in rows], yerr=[r["rq_sd"] for r in rows], fmt="s", color=PL.ORANGE,
                ms=4, capsize=2, lw=0.8, zorder=3, label="random direction (dᵀHd / ‖d‖²)")
    ax.scatter(x, [abs(r["lam_min"]) for r in rows], color=PL.INK2, s=18, marker="v", zorder=3,
               label="|smallest eigenvalue|")
    ax.set_yscale("log")
    ax.set_xticks(x, [r["label"] for r in rows], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("curvature")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    PL.save(fig, out / "hessian")


def main():
    args = parse_args()
    out = results_dir(args.tag)

    if args.replot:
        meta, z = load_result(out / "hessian.npz")
        rows = []
        for i, label in enumerate(meta["labels"]):
            row = {key: z[key][i] for key in KEYS}
            row["label"] = label
            rows.append(row)
        plot(rows, out)
        return

    rows = []
    for ref, label in zip(args.refs, args.labels):
        t0 = time.time()
        r = measure(ref, args.k, args.tol, args.maxiter)
        r["label"] = label
        rows.append(r)
        warning = "" if r["lam_max_converged"] and r["lam_min_converged"] else "  (not fully converged)"
        print(f"[{label}] lambda_max {r['lam_max']:.4g}  lambda_min {r['lam_min']:.3g}  "
              f"random-direction curvature {r['rq_mean']:.3g} ± {r['rq_sd']:.2g}  "
              f"-> lambda_max is {r['ratio']:.0f}x the random-direction value; "
              f"|lambda_min| / lambda_max = {r['neg_ratio']:.3f}  "
              f"({r['n_hvp']} HVPs, {time.time() - t0:.0f}s){warning}", flush=True)

    meta = dict(refs=args.refs, labels=args.labels, k=args.k, tol=args.tol, **hessian.method_meta())
    save_result(out / "hessian.npz", meta, **{key: np.array([r[key] for r in rows]) for key in KEYS})
    plot(rows, out)


if __name__ == "__main__":
    main()
