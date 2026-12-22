"""Helpers for parameter dicts.

A model's parameters are a dict {name: array}. Each model also has a "spec", a dict
{name: filter axis}, that says which axis of a tensor indexes its filters. We need
this for filter normalization.

Dense layers compute x @ W + b with W of shape (fan_in, fan_out), so a filter (the
weights going into one output unit) is a column of W, axis 1. Embedding tables have
one filter per row, axis 0. Biases and layer norm parameters have no filters, so
their entry is None.
"""
import numpy as np


def lincomb(base, coeffs, dirs):
    """base + sum_i coeffs[i] * dirs[i], as a new dict (base is not changed)."""
    out = {}
    for k, v in base.items():
        x = v.copy()
        for c, d in zip(coeffs, dirs):
            if c != 0.0:
                x += np.asarray(c, dtype=v.dtype) * d[k]
        out[k] = x
    return out


def sub(a, b):
    return {k: a[k] - b[k] for k in a}


def scale(a, c):
    return {k: a[k] * c for k in a}


def astype(p, dtype):
    return {k: v.astype(dtype) for k, v in p.items()}


def dot(a, b):
    return float(sum(np.vdot(a[k].astype(np.float64), b[k].astype(np.float64)) for k in a))


def norm(a):
    return float(np.sqrt(dot(a, a)))


def cosine(a, b):
    return dot(a, b) / (norm(a) * norm(b) + 1e-30)


def weight_norm(params, spec):
    # norm of the weight matrices and embeddings only (no biases, no layer norm)
    total = sum(np.sum(v.astype(np.float64) ** 2) for k, v in params.items() if spec[k] is not None)
    return float(np.sqrt(total))


def num_params(p):
    return int(sum(v.size for v in p.values()))


def flatten(p, dtype=np.float64):
    return np.concatenate([v.ravel().astype(dtype) for v in p.values()])


def unflatten(vec, like):
    """Inverse of flatten: cut vec back into tensors with the shapes of `like`."""
    out = {}
    i = 0
    for k, v in like.items():
        out[k] = vec[i:i + v.size].reshape(v.shape).astype(v.dtype)
        i += v.size
    assert i == vec.size, "vector length does not match the parameters"
    return out
