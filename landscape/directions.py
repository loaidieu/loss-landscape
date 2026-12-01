"""Perturbation directions: random, normalized, and trajectory-derived (PCA).

Normalization schemes (Li et al. 2018, Sec. 4 and App. A.2), applied to a random
Gaussian direction ``d`` given the parameters ``theta`` at the slice center:

  'none'   - raw N(0, 1) entries. Step sizes are in absolute parameter units, so
             the picture depends on the weight scale (the Fig. 2 artefact).
  'global' - the whole direction is rescaled so ||d|| = ||theta||. One scale for
             the whole model; layers of very different norm are treated alike.
  'layer'  - each tensor rescaled so ||d_l|| = ||theta_l||.
  'filter' - each filter rescaled so ||d_{l,j}|| = ||theta_{l,j}|| (the paper's
             method; Eq. in Sec. 4).

1-D tensors (biases, LayerNorm gains/biases) have no natural notion of a filter.
``one_d='zero'`` leaves them unperturbed (the reference code's default
``ignore='biasbn'``); ``one_d='include'`` treats them like everything else
(under 'filter' each scalar is its own filter, i.e. |d_i| = |theta_i|).
"""
from __future__ import annotations

import numpy as np

from . import params as P

NORMALIZATIONS = ("none", "global", "layer", "filter")
ONE_D_POLICIES = ("zero", "include")


def _filter_norms(x, axis):
    """Frobenius norm of every slice ``x.take(j, axis)``; keepdims for broadcasting."""
    other = tuple(i for i in range(x.ndim) if i != axis)
    return np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=other, keepdims=True))


def random_direction(params, rng):
    return {k: rng.standard_normal(v.shape).astype(v.dtype) for k, v in params.items()}


def normalize_direction(d, params, spec, norm="filter", one_d="zero", eps=1e-10):
    if norm not in NORMALIZATIONS:
        raise ValueError(f"norm must be one of {NORMALIZATIONS}")
    if one_d not in ONE_D_POLICIES:
        raise ValueError(f"one_d must be one of {ONE_D_POLICIES}")
    out = {}
    for k, dv in d.items():
        w, s = params[k], spec[k]
        if s.is_1d and one_d == "zero":
            out[k] = np.zeros_like(dv)
            continue
        dv = dv.astype(np.float64)
        if norm in ("none", "global"):
            nd = dv
        elif norm == "layer":
            nd = dv * (np.linalg.norm(w) / (np.linalg.norm(dv) + eps))
        else:  # filter
            if s.is_1d:  # every scalar is its own filter
                nd = dv * (np.abs(w) / (np.abs(dv) + eps))
            else:
                nd = dv * (_filter_norms(w, s.filter_axis) / (_filter_norms(dv, s.filter_axis) + eps))
        out[k] = nd.astype(w.dtype)
    if norm == "global":
        active = [k for k in out if not (spec[k].is_1d and one_d == "zero")]
        wn = np.sqrt(sum(np.sum(params[k].astype(np.float64) ** 2) for k in active))
        dn = np.sqrt(sum(np.sum(out[k].astype(np.float64) ** 2) for k in active))
        out = {k: (v * (wn / (dn + eps))).astype(v.dtype) for k, v in out.items()}
    return out


DIRECTION_STREAM = 271828  # keeps direction draws independent of model-init draws


def random_directions(params, spec, seed, n=2, norm="filter", one_d="zero"):
    """``n`` independent random directions drawn from ``default_rng([STREAM, seed])``.

    The raw Gaussian draws depend only on ``seed`` and tensor shapes, so the same
    seed gives the *same underlying random directions* across normalizations and
    across checkpoints -- this is what makes those comparisons controlled.

    The separate stream matters: models are initialized with ``default_rng(seed)``,
    so drawing directions from ``default_rng(seed)`` too would make "random"
    direction 0 equal to the (normalized) initial weights for that seed.
    """
    rng = np.random.default_rng([DIRECTION_STREAM, seed])
    raw = [random_direction(params, rng) for _ in range(n)]
    return [normalize_direction(d, params, spec, norm, one_d) for d in raw]


def mask_1d(d, spec):
    return {k: (np.zeros_like(v) if spec[k].is_1d else v) for k, v in d.items()}


# --------------------------------------------------------------------------- #
# Trajectory-derived directions
# --------------------------------------------------------------------------- #
def pca_directions(trajectory, center, spec=None, n_components=2, one_d="zero",
                   center_rows=True):
    """PCA of the displacements ``theta_i - center`` along a training trajectory.

    Follows Li et al. Sec. 7 / their ``setup_PCA_directions``: rows are
    ``theta_i - theta_final``; like sklearn's PCA, rows are mean-centred before
    the SVD (``center_rows=True``). Returns orthonormal directions (unit norm in
    flattened parameter space) and the explained-variance ratio of *all*
    components, so the caller can report how much of the path the plane holds.
    """
    rows = []
    for th in trajectory:
        diff = P.sub(th, center)
        if spec is not None and one_d == "zero":
            diff = mask_1d(diff, spec)
        rows.append(P.flatten(diff))
    M = np.stack(rows)
    M = M[np.linalg.norm(M, axis=1) > 0]  # drop the centre itself if present
    if center_rows:
        M = M - M.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    evr = s ** 2 / np.sum(s ** 2)
    dirs = [P.unflatten(Vt[i], center) for i in range(n_components)]
    return dirs, evr, s


def renormalize(dirs, params, spec, norm="filter", one_d="zero"):
    """Apply a normalization scheme to given (e.g. PCA) directions."""
    return [normalize_direction(d, params, spec, norm, one_d) for d in dirs]


def project(points, center, dirs):
    """Least-squares coordinates of ``points`` in the affine plane ``center + span(dirs)``.

    Works for non-orthogonal directions (e.g. after filter normalization). Also
    returns the relative residual ||x - x_hat|| / ||x - center|| for every point:
    the part of the displacement that the plane does not contain.
    """
    A = np.stack([P.flatten(d) for d in dirs], axis=1)  # (n, k)
    X = np.stack([P.flatten(P.sub(p, center)) for p in points], axis=1)  # (n, m)
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)  # (k, m)
    resid = X - A @ coef
    disp = np.linalg.norm(X, axis=0)
    rel = np.where(disp > 0, np.linalg.norm(resid, axis=0) / np.maximum(disp, 1e-30), 0.0)
    return coef.T, rel
