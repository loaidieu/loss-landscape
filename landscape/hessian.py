"""Second-order quantities from first-order code (no autodiff needed).

Hessian-vector products use a central difference of exact gradients,
    H v  ~=  (g(theta + eps v) - g(theta - eps v)) / (2 eps),
evaluated in float64 with a *very* small relative step (DEFAULT_REL_EPS = 1e-7).

Why so small: a ReLU network's loss is only piecewise smooth. With a step of
1e-4 (relative), dozens of (example, unit) pairs switch on/off inside the
finite-difference interval and each adds a spurious spike, so the estimate is
not d^T H d (observed: 2.30 vs. the true 0.116). Between 1e-6 and 1e-8 the
estimate is stable (no crossings, negligible float64 round-off); this equals the
almost-everywhere Hessian that autodiff would return. For smooth models (the GELU
transformer) every step size from 1e-4 to 1e-8 agrees to 6 significant digits. Extreme eigenvalues use
ARPACK's implicitly-restarted Lanczos (scipy.sparse.linalg.eigsh), the method
Li et al. cite for their Fig. 7.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from . import params as P

DEFAULT_REL_EPS = 1e-7


def hvp(grad_fn, theta, v, rel_eps=DEFAULT_REL_EPS):
    t = P.astype(theta, np.float64)
    v = P.astype(v, np.float64)
    eps = rel_eps * P.norm(t) / (P.norm(v) + 1e-30)
    gp, gm = grad_fn(P.lincomb(t, [eps], [v])), grad_fn(P.lincomb(t, [-eps], [v]))
    return {k: (gp[k] - gm[k]) / (2 * eps) for k in t}


def directional_curvature(grad_fn, theta, d, rel_eps=DEFAULT_REL_EPS):
    """d^T H d: the second derivative at alpha = 0 of the 1-D slice L(theta + alpha d)."""
    return P.dot(P.astype(d, np.float64), hvp(grad_fn, theta, d, rel_eps))


def extreme_eigenvalues(grad_fn, theta, k=1, tol=1e-3, maxiter=300, rel_eps=DEFAULT_REL_EPS):
    """(lambda_min, lambda_max) of the Hessian via Lanczos on the HVP operator."""
    t64 = P.astype(theta, np.float64)
    n = P.num_params(t64)
    op = LinearOperator((n, n), dtype=np.float64,
                        matvec=lambda x: P.flatten(hvp(grad_fn, t64, P.unflatten(np.ravel(x), t64), rel_eps)))
    lmax = eigsh(op, k=k, which="LA", tol=tol, maxiter=maxiter, return_eigenvectors=False)
    lmin = eigsh(op, k=k, which="SA", tol=tol, maxiter=maxiter, return_eigenvectors=False)
    return float(np.min(lmin)), float(np.max(lmax))
