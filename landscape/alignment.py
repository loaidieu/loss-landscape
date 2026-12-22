"""Permutation alignment of two MLPs by weight matching (Ainsworth et al. 2023).

Two networks trained from different seeds can compute almost the same function with
their hidden units in a different order. Weight matching finds the permutation of B's
hidden units that makes B's weights as close as possible to A's. With the other layers
fixed, the best permutation of one layer is a linear assignment problem, so we solve
one layer at a time with the Hungarian method and repeat until nothing changes.
The permuted B computes exactly the same function as the original B.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import mlp


def layer_similarity(pa, pb, perms, l, n_layers):
    # S[j, k] = similarity of unit j of A and unit k of B in hidden layer l,
    # using the current permutations of the layers next to it
    Wa = pa[f"W{l}"].astype(np.float64)
    Wb = pb[f"W{l}"].astype(np.float64)
    if l > 0:
        Wb = Wb[perms[l - 1], :]  # rows of W_l belong to the previous layer
    S = Wa.T @ Wb + np.outer(pa[f"b{l}"], pb[f"b{l}"])

    Va = pa[f"W{l + 1}"].astype(np.float64)
    Vb = pb[f"W{l + 1}"].astype(np.float64)
    if l + 1 < n_layers - 1:
        Vb = Vb[:, perms[l + 1]]  # columns of W_{l+1} belong to the next hidden layer
    return S + Va @ Vb.T


def weight_matching(pa, pb, max_iter=100, seed=0):
    """Permutations (one per hidden layer) that align pb to pa, and the number of sweeps.

    perms[l][j] = k means unit j of the aligned B is unit k of the original B.
    """
    L = mlp.n_layers(pa)
    hidden = list(range(L - 1))
    perms = [np.arange(pa[f"W{l}"].shape[1]) for l in hidden]
    rng = np.random.default_rng(seed)
    for sweep in range(1, max_iter + 1):
        changed = False
        for l in rng.permutation(hidden):
            S = layer_similarity(pa, pb, perms, l, L)
            _, new_perm = linear_sum_assignment(S, maximize=True)
            if not np.array_equal(new_perm, perms[l]):
                perms[l] = new_perm
                changed = True
        if not changed:
            return perms, sweep
    return perms, max_iter


def apply_permutations(params, perms):
    # reorder the hidden units; the network still computes the same function
    for l, perm in enumerate(perms):
        params = mlp.permute_neurons(params, l, perm)
    return params
