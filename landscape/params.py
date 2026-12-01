"""Parameter containers and vector-space operations on them.

A model's parameters are a plain ordered ``dict`` mapping a name to an
``np.ndarray``. Every model also exposes a ``spec`` (``dict`` name -> ParamSpec)
that records what each tensor *is*. Direction normalization needs this, because
"normalize each filter" only makes sense once we know which axis of a tensor
indexes its filters (output units).

Layout convention used throughout this repo: dense layers compute ``x @ W + b``
with ``W`` of shape ``(fan_in, fan_out)``, so a filter (the weights producing one
output unit) is a *column* of ``W`` -> ``filter_axis = 1``. Embedding tables of
shape ``(rows, d)`` use ``filter_axis = 0`` (one row per token / position), which
matches the reference implementation's convention for ``nn.Embedding``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    kind: str                      # 'weight' | 'bias' | 'norm_gain' | 'norm_bias' | 'embed'
    filter_axis: int | None = None  # axis indexing filters; None for 1-D tensors

    @property
    def is_1d(self) -> bool:
        return self.filter_axis is None


# --------------------------------------------------------------------------- #
# Elementwise / linear-algebra helpers on parameter dicts
# --------------------------------------------------------------------------- #
def tree_map(f, *trees):
    return {k: f(*(t[k] for t in trees)) for k in trees[0]}


def copy(p):
    return {k: v.copy() for k, v in p.items()}


def zeros_like(p):
    return {k: np.zeros_like(v) for k, v in p.items()}


def astype(p, dtype):
    return {k: v.astype(dtype) for k, v in p.items()}


def add(a, b):
    return {k: a[k] + b[k] for k in a}


def sub(a, b):
    return {k: a[k] - b[k] for k in a}


def scale(a, c):
    return {k: a[k] * c for k in a}


def lincomb(base, coeffs, dirs):
    """Return ``base + sum_i coeffs[i] * dirs[i]`` (new dict, ``base`` untouched)."""
    out = {}
    for k, v in base.items():
        acc = v.copy()
        for c, d in zip(coeffs, dirs):
            if c != 0.0:
                acc += np.asarray(c, dtype=v.dtype) * d[k]
        out[k] = acc
    return out


def dot(a, b) -> float:
    return float(sum(np.vdot(a[k].astype(np.float64), b[k].astype(np.float64)) for k in a))


def norm(a) -> float:
    return float(np.sqrt(dot(a, a)))


def cosine(a, b) -> float:
    return dot(a, b) / (norm(a) * norm(b) + 1e-30)


def num_params(p) -> int:
    return int(sum(v.size for v in p.values()))


def flatten(p, dtype=np.float64) -> np.ndarray:
    return np.concatenate([v.ravel().astype(dtype) for v in p.values()])


def unflatten(vec, like):
    out, i = {}, 0
    for k, v in like.items():
        out[k] = vec[i:i + v.size].reshape(v.shape).astype(v.dtype)
        i += v.size
    assert i == vec.size, "vector length does not match parameter template"
    return out


# --------------------------------------------------------------------------- #
# Checkpoint I/O
# --------------------------------------------------------------------------- #
def save(path, params, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"p::{k}": v for k, v in params.items()},
             __meta__=np.array(json.dumps(meta)))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        params = {k[3:]: z[k] for k in z.files if k.startswith("p::")}
        meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
    return params, meta


def spec_to_json(spec):
    return {k: asdict(v) for k, v in spec.items()}
