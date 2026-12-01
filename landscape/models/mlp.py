"""ReLU multilayer perceptron with hand-written backprop (NumPy only).

Parameters: ``W{l}`` of shape (fan_in, fan_out) and ``b{l}`` of shape (fan_out,),
for l = 0..L-1; the forward pass is ``h_{l+1} = relu(h_l @ W_l + b_l)`` with no
ReLU on the last layer. Loss = mean softmax cross-entropy.
"""
from __future__ import annotations

import numpy as np

from ..params import ParamSpec


def init(sizes, seed=0, dtype=np.float32):
    """He-normal weights, zero biases. ``sizes`` e.g. (784, 128, 128, 10)."""
    rng = np.random.default_rng(seed)
    p = {}
    for l, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
        p[f"W{l}"] = (rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi)).astype(dtype)
        p[f"b{l}"] = np.zeros(fo, dtype=dtype)
    return p


def spec(params):
    return {k: (ParamSpec("weight", 1) if k.startswith("W") else ParamSpec("bias"))
            for k in params}


def n_layers(params):
    return sum(k.startswith("W") for k in params)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def forward(params, X):
    L = n_layers(params)
    hs = [X]
    h = X
    for l in range(L):
        z = h @ params[f"W{l}"] + params[f"b{l}"]
        h = np.maximum(z, 0) if l < L - 1 else z
        hs.append(h)
    return h, hs


def loss_and_grad(params, X, y):
    logits, hs = forward(params, X)
    lp = log_softmax(logits)
    n = len(y)
    loss = -lp[np.arange(n), y].mean()
    g = np.exp(lp)
    g[np.arange(n), y] -= 1.0
    g /= n
    grads = {}
    L = n_layers(params)
    for l in reversed(range(L)):
        h_in = hs[l]
        grads[f"W{l}"] = h_in.T @ g
        grads[f"b{l}"] = g.sum(axis=0)
        if l > 0:
            g = (g @ params[f"W{l}"].T) * (hs[l] > 0)
    return float(loss), grads


def evaluate(params, X, y, batch=10000):
    tot_loss, correct = 0.0, 0
    for i in range(0, len(X), batch):
        logits, _ = forward(params, X[i:i + batch])
        lp = log_softmax(logits.astype(np.float64))
        yb = y[i:i + batch]
        tot_loss += -lp[np.arange(len(yb)), yb].sum()
        correct += int((lp.argmax(axis=1) == yb).sum())
    return tot_loss / len(X), correct / len(X)


def rescale_neurons(params, layer, factors):
    """Function-preserving ReLU symmetry: scale the incoming weights and bias of
    hidden layer ``layer`` by ``factors`` (> 0, one per unit) and the outgoing
    rows of the next weight matrix by ``1 / factors``."""
    factors = np.asarray(factors, dtype=params[f"W{layer}"].dtype)
    assert np.all(factors > 0) and layer < n_layers(params) - 1
    p = {k: v.copy() for k, v in params.items()}
    p[f"W{layer}"] *= factors[None, :]
    p[f"b{layer}"] *= factors
    p[f"W{layer + 1}"] /= factors[:, None]
    return p


def permute_neurons(params, layer, perm):
    """Function-preserving permutation of the units of hidden layer ``layer``."""
    p = {k: v.copy() for k, v in params.items()}
    p[f"W{layer}"] = p[f"W{layer}"][:, perm]
    p[f"b{layer}"] = p[f"b{layer}"][perm]
    p[f"W{layer + 1}"] = p[f"W{layer + 1}"][perm, :]
    return p
