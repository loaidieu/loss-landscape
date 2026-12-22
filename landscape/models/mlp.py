"""ReLU MLP with a hand-written backward pass.

Parameters are W0, b0, W1, b1, ... with W{l} of shape (fan_in, fan_out).
Forward: h_{l+1} = relu(h_l @ W_l + b_l), no ReLU after the last layer.
Loss: mean softmax cross-entropy.
"""
import numpy as np


def init(sizes, seed=0, dtype=np.float32):
    # He init for the weights, zero biases. sizes is e.g. (784, 128, 128, 10)
    rng = np.random.default_rng(seed)
    p = {}
    for l, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        p[f"W{l}"] = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(dtype)
        p[f"b{l}"] = np.zeros(fan_out, dtype=dtype)
    return p


def spec(params):
    # filter axis of each tensor: the columns of W are the filters, biases have none
    return {k: (1 if k.startswith("W") else None) for k in params}


def n_layers(params):
    return sum(k.startswith("W") for k in params)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def forward(params, X):
    # returns the logits and the activations of every layer (needed for backprop)
    L = n_layers(params)
    h = X
    hs = [X]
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

    # gradient of the mean cross-entropy w.r.t. the logits: (softmax - onehot) / n
    g = np.exp(lp)
    g[np.arange(n), y] -= 1.0
    g /= n

    grads = {}
    for l in reversed(range(n_layers(params))):
        grads[f"W{l}"] = hs[l].T @ g
        grads[f"b{l}"] = g.sum(axis=0)
        if l > 0:
            g = (g @ params[f"W{l}"].T) * (hs[l] > 0)  # back through the ReLU
    return float(loss), grads


def evaluate(params, X, y, batch=10000):
    # (mean loss, accuracy), log-softmax done in float64
    total_loss = 0.0
    correct = 0
    for i in range(0, len(X), batch):
        logits, _ = forward(params, X[i:i + batch])
        lp = log_softmax(logits.astype(np.float64))
        yb = y[i:i + batch]
        total_loss += -lp[np.arange(len(yb)), yb].sum()
        correct += int((lp.argmax(axis=1) == yb).sum())
    return total_loss / len(X), correct / len(X)


def rescale_neurons(params, layer, factors):
    """ReLU symmetry: multiply the incoming weights and bias of each unit in hidden layer
    `layer` by a factor > 0 and divide its outgoing weights by the same factor.
    The network still computes exactly the same function."""
    factors = np.asarray(factors, dtype=params[f"W{layer}"].dtype)
    assert np.all(factors > 0) and layer < n_layers(params) - 1
    p = {k: v.copy() for k, v in params.items()}
    p[f"W{layer}"] *= factors[None, :]
    p[f"b{layer}"] *= factors
    p[f"W{layer + 1}"] /= factors[:, None]
    return p


def permute_neurons(params, layer, perm):
    # reorder the units of hidden layer `layer` (also keeps the function the same)
    p = {k: v.copy() for k, v in params.items()}
    p[f"W{layer}"] = p[f"W{layer}"][:, perm]
    p[f"b{layer}"] = p[f"b{layer}"][perm]
    p[f"W{layer + 1}"] = p[f"W{layer + 1}"][perm, :]
    return p
