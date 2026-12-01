"""Optimizers and learning-rate schedules on parameter dicts (in-place updates)."""
from __future__ import annotations

import math

import numpy as np


class SGD:
    """SGD with heavy-ball momentum and *coupled* L2 weight decay (g += wd * theta),
    the setting used by Li et al. (their CIFAR runs use SGD, momentum 0.9)."""

    def __init__(self, params, momentum=0.9, weight_decay=0.0, decay_1d=True, spec=None):
        self.m, self.wd = momentum, weight_decay
        self.buf = {k: np.zeros_like(v) for k, v in params.items()}
        self.decay = {k: (decay_1d or spec is None or not spec[k].is_1d) for k in params}

    def step(self, params, grads, lr):
        for k, g in grads.items():
            if self.wd and self.decay[k]:
                g = g + self.wd * params[k]
            self.buf[k] = self.m * self.buf[k] + g
            params[k] -= lr * self.buf[k]


class AdamW:
    def __init__(self, params, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, spec=None):
        self.b1, self.b2 = betas
        self.eps, self.wd, self.t = eps, weight_decay, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        # no decay on 1-D tensors (biases, LayerNorm), standard practice
        self.decay = {k: (spec is None or not spec[k].is_1d) for k in params}

    def step(self, params, grads, lr):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
            if self.wd and self.decay[k]:
                upd = upd + self.wd * params[k]
            params[k] -= (lr * upd).astype(params[k].dtype)


def step_schedule(base, milestones, gamma=0.1):
    """lr(epoch) = base * gamma ** (number of milestones <= epoch)."""
    return lambda e: base * gamma ** sum(e >= m for m in milestones)


def warmup_cosine(base, total, warmup, final_frac=0.1):
    def f(t):
        if t < warmup:
            return base * (t + 1) / warmup
        r = (t - warmup) / max(1, total - warmup)
        return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * r)))
    return f
