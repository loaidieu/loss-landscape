"""1-D interpolation and 1-D / 2-D slices of the loss around a parameter vector.

All functions take an ``eval_fn(params) -> dict[str, float]`` so that one pass
over the parameter grid can evaluate several metrics (e.g. train/val loss and
accuracy on fixed evaluation subsets) for exactly the same parameters.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import params as P


def _collect(rows):
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def interpolate(eval_fn, theta_a, theta_b, alphas):
    """f(alpha) = L((1-alpha) theta_a + alpha theta_b)  (Goodfellow et al. 2015)."""
    d = P.sub(theta_b, theta_a)
    return _collect([eval_fn(P.lincomb(theta_a, [a], [d])) for a in alphas])


def slice_1d(eval_fn, center, d, alphas):
    """f(alpha) = L(center + alpha d)."""
    return _collect([eval_fn(P.lincomb(center, [a], [d])) for a in alphas])


def slice_2d(eval_fn, center, d1, d2, alphas, betas, verbose=True):
    """f(alpha, beta) = L(center + alpha d1 + beta d2) on a grid.

    Returns ``{metric: array of shape (len(betas), len(alphas))}`` so that
    ``plt.contour(alphas, betas, Z)`` works directly.
    """
    alphas, betas = np.asarray(alphas), np.asarray(betas)
    out, t0, n = None, time.time(), len(alphas) * len(betas)
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            r = eval_fn(P.lincomb(center, [a, b], [d1, d2]))
            if out is None:
                out = {k: np.full((len(betas), len(alphas)), np.nan) for k in r}
            for k, v in r.items():
                out[k][i, j] = v
        if verbose:
            done = (i + 1) * len(alphas)
            el = time.time() - t0
            print(f"\r  slice_2d {done}/{n} points, {el:.0f}s elapsed, "
                  f"~{el / done * (n - done):.0f}s left", end="", file=sys.stderr)
    if verbose:
        print(file=sys.stderr)
    return out


def save_result(path, meta, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)


def load_result(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        arrays = {k: z[k] for k in z.files if k != "__meta__"}
    return meta, arrays
