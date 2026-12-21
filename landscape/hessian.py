"""Curvature from gradients: Hessian-vector products, d^T H d and the extreme eigenvalues.

We have exact gradients but no autodiff, so the Hessian-vector product is a central
difference of two gradients (in float64):

    H v ~= (g(theta + eps v) - g(theta - eps v)) / (2 eps)

The step has to be very small. The ReLU MLP is only piecewise smooth, and with a
relative step of 1e-4 lots of ReLUs switch on or off inside the step, which made the
curvature about 20x too big. Even 1e-7 was not always safe (it failed for the batch
4096 MLP without weight decay), so the step is adaptive: we start at 1e-7 and divide
it by 10 until two steps in a row agree to 1e-3. A ReLU switch gives a spike that does
not shrink with the step, so if two steps agree, neither one hit a switch. For the
transformer (GELU, smooth) all steps from 1e-4 to 1e-8 give the same answer anyway.

The eigenvalues use Lanczos (scipy's eigsh), as in Li et al. Fig. 7.
"""
import warnings

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from . import params as P

REL_EPS = 1e-7       # first step, relative to ||theta|| / ||v||
HVP_RTOL = 1e-3      # two steps agree if they differ by less than this (relative)
MIN_REL_EPS = 1e-11  # below this float64 round-off takes over


def method_meta():
    # saved with every curvature result, so we can tell results of an older method apart
    return dict(hvp_eps=REL_EPS, hvp_rtol=HVP_RTOL)


def is_current(meta):
    return meta.get("hvp_eps") == REL_EPS and meta.get("hvp_rtol") == HVP_RTOL


def hvp_fixed_step(grad_fn, theta, v, rel_eps):
    eps = rel_eps * P.norm(theta) / (P.norm(v) + 1e-30)
    g_plus = grad_fn(P.lincomb(theta, [eps], [v]))
    g_minus = grad_fn(P.lincomb(theta, [-eps], [v]))
    return {k: (g_plus[k] - g_minus[k]) / (2 * eps) for k in theta}


def hvp(grad_fn, theta, v, rel_eps=REL_EPS, adaptive=True):
    theta = P.astype(theta, np.float64)
    v = P.astype(v, np.float64)
    hv = hvp_fixed_step(grad_fn, theta, v, rel_eps)
    if not adaptive:
        return hv
    # make the step 10x smaller until two steps in a row agree
    while rel_eps / 10 >= MIN_REL_EPS:
        hv_small = hvp_fixed_step(grad_fn, theta, v, rel_eps / 10)
        diff = P.norm(P.sub(hv, hv_small))
        if diff <= HVP_RTOL * max(P.norm(hv), P.norm(hv_small)):
            return hv
        hv = hv_small
        rel_eps = rel_eps / 10
    warnings.warn("hvp: no two step sizes agreed, using the smallest one", RuntimeWarning)
    return hv


def directional_curvature(grad_fn, theta, d, rel_eps=REL_EPS, adaptive=True):
    # d^T H d = second derivative of L(theta + alpha d) at alpha = 0
    return P.dot(P.astype(d, np.float64), hvp(grad_fn, theta, d, rel_eps, adaptive))


def extreme_eigenvalues(grad_fn, theta, tol=1e-2, maxiter=100):
    """Largest and smallest eigenvalue of the Hessian, by Lanczos on the HVP.

    If ARPACK doesn't converge, we keep its best guess and set the "_converged" flag
    to False instead of crashing. Also returns how many HVPs it took.
    """
    theta = P.astype(theta, np.float64)
    n = P.num_params(theta)
    n_calls = 0

    def matvec(x):
        nonlocal n_calls
        n_calls += 1
        v = P.unflatten(np.ravel(x), theta)
        return P.flatten(hvp(grad_fn, theta, v))

    H = LinearOperator((n, n), dtype=np.float64, matvec=matvec)
    out = {}
    for which, name in [("LA", "lam_max"), ("SA", "lam_min")]:
        try:
            vals = eigsh(H, k=1, which=which, tol=tol, maxiter=maxiter, return_eigenvectors=False)
            out[name] = float(vals[0])
            out[name + "_converged"] = True
        except ArpackNoConvergence as e:
            out[name] = float(e.eigenvalues[0]) if len(e.eigenvalues) else float("nan")
            out[name + "_converged"] = False
    out["n_hvp"] = n_calls
    return out
