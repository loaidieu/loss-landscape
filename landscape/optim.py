"""SGD and AdamW on parameter dicts (they update the arrays in place), and lr schedules."""
import math

import numpy as np


class SGD:
    # SGD with momentum and plain L2 weight decay added to the gradient (g += wd * theta),
    # which is the setup Li et al. use for their CIFAR runs
    def __init__(self, params, momentum=0.9, weight_decay=0.0):
        self.momentum = momentum
        self.wd = weight_decay
        self.buf = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, lr):
        for k, g in grads.items():
            if self.wd:
                g = g + self.wd * params[k]
            self.buf[k] = self.momentum * self.buf[k] + g
            params[k] -= lr * self.buf[k]


class AdamW:
    # decoupled weight decay, and no decay on biases / layer norm (spec[k] is None)
    def __init__(self, params, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, spec=None):
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.decay = {k: (spec is None or spec[k] is not None) for k in params}

    def step(self, params, grads, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            update = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
            if self.wd and self.decay[k]:
                update = update + self.wd * params[k]
            params[k] -= (lr * update).astype(params[k].dtype)


def step_schedule(base, milestones, gamma=0.1):
    # lr is multiplied by gamma at every milestone epoch
    return lambda epoch: base * gamma ** sum(epoch >= m for m in milestones)


def warmup_cosine(base, total, warmup, final_frac=0.1):
    # linear warmup, then cosine decay down to final_frac * base
    def lr(t):
        if t < warmup:
            return base * (t + 1) / warmup
        r = (t - warmup) / max(1, total - warmup)
        return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * r)))
    return lr
