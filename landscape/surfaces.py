"""1-D interpolation and 1-D / 2-D slices of the loss.

All of them take eval_fn(params), which returns a dict like {"train_loss": ..., "val_loss": ...}
(see tasks.eval_fn). So one pass over the grid gives every metric at the same points.
"""
import sys
import time

import numpy as np

from . import params as P


def to_arrays(rows):
    # list of dicts -> dict of arrays
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def interpolate(eval_fn, theta_a, theta_b, alphas):
    # L((1 - alpha) theta_a + alpha theta_b)  (Goodfellow et al. 2015)
    d = P.sub(theta_b, theta_a)
    return to_arrays([eval_fn(P.lincomb(theta_a, [a], [d])) for a in alphas])


def slice_1d(eval_fn, center, d, alphas):
    # L(center + alpha d)
    return to_arrays([eval_fn(P.lincomb(center, [a], [d])) for a in alphas])


def slice_2d(eval_fn, center, d1, d2, alphas, betas, verbose=True):
    """L(center + alpha d1 + beta d2) on a grid.

    Every metric comes back as an array of shape (len(betas), len(alphas)),
    so plt.contour(alphas, betas, Z) works directly.
    """
    out = {}
    n_total = len(alphas) * len(betas)
    t0 = time.time()
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            r = eval_fn(P.lincomb(center, [a, b], [d1, d2]))
            for k, v in r.items():
                if k not in out:
                    out[k] = np.full((len(betas), len(alphas)), np.nan)
                out[k][i, j] = v
        if verbose:
            done = (i + 1) * len(alphas)
            elapsed = time.time() - t0
            left = elapsed / done * (n_total - done)
            print(f"\r  {done}/{n_total} grid points, {elapsed:.0f}s so far, ~{left:.0f}s left",
                  end="", file=sys.stderr)
    if verbose:
        print(file=sys.stderr)
    return out
