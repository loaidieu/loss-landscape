"""Layers of the transformer, each with a forward and a backward function.

The forward functions return (output, cache) and the backward functions take the
gradient of the output plus that cache, and return the gradient of the input.
Parameter gradients go into the `grads` dict (layer norm returns them instead).
The parameters of a layer are params[prefix + name], e.g. "h0.attn." + "Wq".
"""
import numpy as np

GELU_C = float(np.sqrt(2.0 / np.pi))  # for the tanh approximation of GELU


def causal_mask(T):
    # True above the diagonal: position t can't look at positions after t
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def layer_norm_forward(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd)


def layer_norm_backward(dy, g, cache):
    # returns d_input, d_gain, d_bias
    xhat, rstd = cache
    D = xhat.shape[-1]
    dg = (dy * xhat).reshape(-1, D).sum(0)
    db = dy.reshape(-1, D).sum(0)
    dxhat = dy * g
    dx = rstd * (dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    return dx, dg, db


def attention_forward(h, params, prefix, n_head, mask):
    # causal multi-head self-attention
    B, T, D = h.shape
    dh = D // n_head

    def split_heads(t):  # (B, T, D) -> (B, heads, T, dh)
        return t.reshape(B, T, n_head, dh).transpose(0, 2, 1, 3)

    q = split_heads(h @ params[prefix + "Wq"] + params[prefix + "bq"])
    k = split_heads(h @ params[prefix + "Wk"] + params[prefix + "bk"])
    v = split_heads(h @ params[prefix + "Wv"] + params[prefix + "bv"])
    scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(dh))
    scores = np.where(mask[:T, :T], -np.inf, scores)
    scores = scores - scores.max(-1, keepdims=True)
    e = np.exp(scores)
    att = e / e.sum(-1, keepdims=True)
    o = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
    out = o @ params[prefix + "Wo"] + params[prefix + "bo"]
    return out, (h, q, k, v, att, o)


def attention_backward(dout, params, prefix, cache, n_head, grads):
    h, q, k, v, att, o = cache
    B, T, D = h.shape
    dh = D // n_head

    def split_heads(t):
        return t.reshape(B, T, n_head, dh).transpose(0, 2, 1, 3)

    def merge_heads(t):
        return t.transpose(0, 2, 1, 3).reshape(B, T, D)

    d2 = dout.reshape(-1, D)
    grads[prefix + "Wo"] = o.reshape(-1, D).T @ d2
    grads[prefix + "bo"] = d2.sum(0)
    do = split_heads(dout @ params[prefix + "Wo"].T)
    datt = do @ v.transpose(0, 1, 3, 2)
    dv = att.transpose(0, 1, 3, 2) @ do
    # backward through the softmax
    dscores = att * (datt - (datt * att).sum(-1, keepdims=True)) * (1.0 / np.sqrt(dh))
    dq = dscores @ k
    dk = dscores.transpose(0, 1, 3, 2) @ q

    h2 = h.reshape(-1, D)
    dh_in = 0.0
    for name, dm in [("q", dq), ("k", dk), ("v", dv)]:
        dm = merge_heads(dm)
        grads[prefix + "W" + name] = h2.T @ dm.reshape(-1, D)
        grads[prefix + "b" + name] = dm.reshape(-1, D).sum(0)
        dh_in = dh_in + dm @ params[prefix + "W" + name].T
    return dh_in


def gelu_mlp_forward(h, params, prefix):
    # feed-forward block: W1, GELU (tanh approximation), W2
    u = h @ params[prefix + "W1"] + params[prefix + "b1"]
    t = np.tanh(GELU_C * (u + 0.044715 * u ** 3))
    a = 0.5 * u * (1.0 + t)
    return a @ params[prefix + "W2"] + params[prefix + "b2"], (h, u, t, a)


def gelu_mlp_backward(dm, params, prefix, cache, grads):
    h, u, t, a = cache
    D, F = h.shape[-1], u.shape[-1]
    grads[prefix + "W2"] = a.reshape(-1, F).T @ dm.reshape(-1, D)
    grads[prefix + "b2"] = dm.reshape(-1, D).sum(0)
    da = dm @ params[prefix + "W2"].T
    du = da * (0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * GELU_C * (1.0 + 3 * 0.044715 * u * u))
    grads[prefix + "W1"] = h.reshape(-1, D).T @ du.reshape(-1, F)
    grads[prefix + "b1"] = du.reshape(-1, F).sum(0)
    return du @ params[prefix + "W1"].T
