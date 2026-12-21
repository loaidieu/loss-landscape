"""Directions for the slices: random ones, how we normalize them, and PCA directions.

The four normalizations of a random Gaussian direction d around the weights theta
(Li et al. 2018, Sec. 4):

    none    raw N(0, 1) entries
    global  scale all of d so that ||d|| = ||theta||
    layer   scale each tensor so that ||d_l|| = ||theta_l||
    filter  scale each filter so that ||d_lj|| = ||theta_lj||   (the paper's method)

By default (one_d="zero") the direction is zero on biases and layer norm parameters,
like the ignore='biasbn' option in the authors' code. With one_d="include" they are
perturbed too (for filter normalization every entry is then its own filter).
"""
import numpy as np

from . import params as P

NORMALIZATIONS = ("none", "global", "layer", "filter")
ONE_D_OPTIONS = ("zero", "include")

# Directions get their own random stream. Models are initialized with default_rng(seed),
# so if we used the same stream here, direction 0 of seed s would just be the initial
# weights of seed s (we had this bug at first).
DIRECTION_STREAM = 271828


def filter_norms(x, axis):
    # norm of every filter of x, with keepdims so it broadcasts against x
    other_axes = tuple(i for i in range(x.ndim) if i != axis)
    return np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=other_axes, keepdims=True))


def random_direction(params, rng):
    return {k: rng.standard_normal(v.shape).astype(v.dtype) for k, v in params.items()}


def normalize_direction(d, params, spec, norm="filter", one_d="zero", eps=1e-10):
    assert norm in NORMALIZATIONS, norm
    assert one_d in ONE_D_OPTIONS, one_d
    out = {}
    for k in d:
        w, axis = params[k], spec[k]
        if axis is None and one_d == "zero":
            out[k] = np.zeros_like(d[k])
            continue
        dk = d[k].astype(np.float64)
        if norm == "layer":
            dk = dk * (np.linalg.norm(w) / (np.linalg.norm(dk) + eps))
        elif norm == "filter" and axis is None:
            dk = dk * (np.abs(w) / (np.abs(dk) + eps))
        elif norm == "filter":
            dk = dk * (filter_norms(w, axis) / (filter_norms(dk, axis) + eps))
        out[k] = dk.astype(w.dtype)

    if norm == "global":
        used = [k for k in out if not (spec[k] is None and one_d == "zero")]
        w_norm = np.sqrt(sum(np.sum(params[k].astype(np.float64) ** 2) for k in used))
        d_norm = np.sqrt(sum(np.sum(out[k].astype(np.float64) ** 2) for k in used))
        for k in out:
            out[k] = (out[k] * (w_norm / (d_norm + eps))).astype(out[k].dtype)
    return out


def random_directions(params, spec, seed, n=2, norm="filter", one_d="zero"):
    """n random directions, normalized to `params`.

    The raw Gaussian draws only depend on the seed and the tensor shapes, so the same
    seed gives the same raw directions for every normalization and every checkpoint.
    That is what makes those comparisons fair.
    """
    rng = np.random.default_rng([DIRECTION_STREAM, seed])
    raw = [random_direction(params, rng) for _ in range(n)]
    return [normalize_direction(d, params, spec, norm, one_d) for d in raw]


def mask_1d(d, spec):
    # set the direction to zero on biases and layer norm parameters
    return {k: (np.zeros_like(v) if spec[k] is None else v) for k, v in d.items()}


def pca_directions(path, center, spec=None, n_components=2, one_d="zero", center_rows=True):
    """PCA of theta_i - center over the checkpoints of a training run (Li et al. Sec. 7).

    The rows are mean-centred before the SVD, like sklearn's PCA, which the authors
    use. Returns unit-norm directions and the explained variance ratio of every
    component (so we can say how much of the path the plane holds).
    """
    rows = []
    for theta in path:
        diff = P.sub(theta, center)
        if spec is not None and one_d == "zero":
            diff = mask_1d(diff, spec)
        rows.append(P.flatten(diff))
    M = np.stack(rows)
    M = M[np.linalg.norm(M, axis=1) > 0]  # drop the center itself
    if center_rows:
        M = M - M.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    explained = s ** 2 / np.sum(s ** 2)
    dirs = [P.unflatten(Vt[i], center) for i in range(n_components)]
    return dirs, explained


def project(points, center, dirs):
    """Least-squares coordinates of each point in the plane center + span(dirs).

    Also returns the relative residual ||x - x_proj|| / ||x - center|| of every point,
    i.e. the part of the displacement that is not in the plane. This works for
    directions that are not orthogonal too.
    """
    A = np.stack([P.flatten(d) for d in dirs], axis=1)                    # (n_params, k)
    X = np.stack([P.flatten(P.sub(p, center)) for p in points], axis=1)   # (n_params, m)
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)                          # (k, m)
    resid = X - A @ coef
    dist = np.linalg.norm(X, axis=0)
    rel = np.where(dist > 0, np.linalg.norm(resid, axis=0) / np.maximum(dist, 1e-30), 0.0)
    return coef.T, rel
