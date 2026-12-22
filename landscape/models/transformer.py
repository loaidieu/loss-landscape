"""Small GPT-style character transformer (pre-layer-norm) with a hand-written backward pass.

    x      = tok_emb[idx] + pos_emb[:T]
    for each block:  x = x + Attn(LN1(x));  x = x + MLP(LN2(x))
    logits = LN_f(x) @ head.W + head.b

The layers themselves are in transformer_layers.py. The loss is the mean next-character
cross-entropy over all positions.
"""
from dataclasses import dataclass

import numpy as np

from .transformer_layers import (attention_backward, attention_forward, causal_mask, gelu_mlp_backward,
                                 gelu_mlp_forward, layer_norm_backward, layer_norm_forward)


@dataclass
class Config:
    vocab_size: int
    block_size: int = 64  # context length
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    d_ff: int = 256


def init(cfg, seed=0, dtype=np.float32):
    # GPT-2 style init: weights ~ N(0, 0.02), but the two projections back into the
    # residual stream (attn.Wo and mlp.W2) get a smaller std. Biases 0, LN gains 1.
    rng = np.random.default_rng(seed)
    d, f, V = cfg.d_model, cfg.d_ff, cfg.vocab_size
    res_std = 0.02 / np.sqrt(2 * cfg.n_layer)

    def normal(*shape, std=0.02):
        return (rng.standard_normal(shape) * std).astype(dtype)

    def zeros(n):
        return np.zeros(n, dtype=dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    # the order of the keys matters: it is the order of the random draws
    p = {"tok_emb": normal(V, d), "pos_emb": normal(cfg.block_size, d)}
    for l in range(cfg.n_layer):
        b = f"h{l}."
        p[b + "ln1.g"], p[b + "ln1.b"] = ones(d), zeros(d)
        for m in "qkv":
            p[b + "attn.W" + m], p[b + "attn.b" + m] = normal(d, d), zeros(d)
        p[b + "attn.Wo"], p[b + "attn.bo"] = normal(d, d, std=res_std), zeros(d)
        p[b + "ln2.g"], p[b + "ln2.b"] = ones(d), zeros(d)
        p[b + "mlp.W1"], p[b + "mlp.b1"] = normal(d, f), zeros(f)
        p[b + "mlp.W2"], p[b + "mlp.b2"] = normal(f, d, std=res_std), zeros(d)
    p["lnf.g"], p["lnf.b"] = ones(d), zeros(d)
    p["head.W"], p["head.b"] = normal(d, V), zeros(V)
    return p


def spec(params):
    # filter axis of each tensor: embeddings have one filter per row, weight matrices
    # one per column, and 1-D tensors (biases, layer norm) have none
    s = {}
    for k, v in params.items():
        if k in ("tok_emb", "pos_emb"):
            s[k] = 0
        elif v.ndim == 2:
            s[k] = 1
        else:
            s[k] = None
    return s


def n_layers(params):
    return sum(k.endswith("ln1.g") for k in params)


def forward(params, idx, n_head, cache=False):
    """Logits of shape (B, T, vocab). With cache=True it also returns what backprop needs."""
    B, T = idx.shape
    mask = causal_mask(T)
    x = params["tok_emb"][idx] + params["pos_emb"][:T][None]
    caches = []
    for l in range(n_layers(params)):
        b = f"h{l}."
        h1, c1 = layer_norm_forward(x, params[b + "ln1.g"], params[b + "ln1.b"])
        a, ca = attention_forward(h1, params, b + "attn.", n_head, mask)
        x = x + a
        h2, c2 = layer_norm_forward(x, params[b + "ln2.g"], params[b + "ln2.b"])
        m, cm = gelu_mlp_forward(h2, params, b + "mlp.")
        x = x + m
        if cache:
            caches.append((c1, ca, c2, cm))
    xf, cf = layer_norm_forward(x, params["lnf.g"], params["lnf.b"])
    logits = xf @ params["head.W"] + params["head.b"]
    if cache:
        return logits, (idx, caches, xf, cf)
    return logits, None


def log_probs(logits, targets):
    # log-softmax in float64, flattened to (B*T, vocab), and the flattened targets
    V = logits.shape[-1]
    z = logits.reshape(-1, V).astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return lp, targets.reshape(-1)


def loss_and_grad(params, windows, n_head):
    """Mean next-character cross-entropy of windows (shape (B, T+1)) and its gradient."""
    idx, targets = windows[:, :-1], windows[:, 1:]
    logits, (idx, caches, xf, cf) = forward(params, idx, n_head, cache=True)
    B, T, V = logits.shape
    lp, t = log_probs(logits, targets)
    N = len(t)
    loss = float(-lp[np.arange(N), t].mean())

    # gradient w.r.t. the logits
    dlogits = np.exp(lp)
    dlogits[np.arange(N), t] -= 1.0
    dlogits = (dlogits / N).astype(logits.dtype).reshape(B, T, V)

    # output head and final layer norm
    g = {}
    D = xf.shape[-1]
    g["head.W"] = xf.reshape(-1, D).T @ dlogits.reshape(-1, V)
    g["head.b"] = dlogits.reshape(-1, V).sum(0)
    dx, g["lnf.g"], g["lnf.b"] = layer_norm_backward(dlogits @ params["head.W"].T, params["lnf.g"], cf)

    # blocks from last to first; each residual branch adds its gradient to dx
    for l in reversed(range(len(caches))):
        b = f"h{l}."
        c1, ca, c2, cm = caches[l]
        dh2 = gelu_mlp_backward(dx, params, b + "mlp.", cm, g)
        dx_mlp, g[b + "ln2.g"], g[b + "ln2.b"] = layer_norm_backward(dh2, params[b + "ln2.g"], c2)
        dx = dx + dx_mlp
        dh1 = attention_backward(dx, params, b + "attn.", ca, n_head, g)
        dx_att, g[b + "ln1.g"], g[b + "ln1.b"] = layer_norm_backward(dh1, params[b + "ln1.g"], c1)
        dx = dx + dx_att

    # embeddings
    dtok = np.zeros_like(params["tok_emb"])
    np.add.at(dtok, idx.reshape(-1), dx.reshape(-1, D))
    g["tok_emb"] = dtok
    dpos = np.zeros_like(params["pos_emb"])
    dpos[:T] = dx.sum(0)
    g["pos_emb"] = dpos
    return loss, {k: g[k] for k in params}  # same key order as params


def evaluate(params, windows, n_head, batch=64):
    # (mean loss, next-character accuracy) over all positions of all windows
    total, correct, N = 0.0, 0, 0
    for i in range(0, len(windows), batch):
        w = windows[i:i + batch]
        logits, _ = forward(params, w[:, :-1], n_head)
        lp, t = log_probs(logits, w[:, 1:])
        total += -lp[np.arange(len(t)), t].sum()
        correct += int((lp.argmax(-1) == t).sum())
        N += len(t)
    return total / N, correct / N


# Rescalings that don't change the function. We use them to test the normalizations.

def rescale_qk(params, layer, factors):
    # q_j -> f_j q_j and k_j -> k_j / f_j leaves every score q.k the same.
    # This scales whole columns (filters) of both Wq and Wk.
    p = {k: v.copy() for k, v in params.items()}
    b = f"h{layer}.attn."
    f = np.asarray(factors, dtype=p[b + "Wq"].dtype)
    p[b + "Wq"] *= f[None, :]
    p[b + "bq"] *= f
    p[b + "Wk"] /= f[None, :]
    p[b + "bk"] /= f
    return p


def rescale_vo(params, layer, factors):
    # v_j -> f_j v_j and row j of Wo -> row / f_j. This scales columns (filters) of Wv,
    # but rows of Wo, i.e. it cuts across Wo's filters.
    p = {k: v.copy() for k, v in params.items()}
    b = f"h{layer}.attn."
    f = np.asarray(factors, dtype=p[b + "Wv"].dtype)
    p[b + "Wv"] *= f[None, :]
    p[b + "bv"] *= f
    p[b + "Wo"] /= f[:, None]
    return p


def generate(params, tok, prompt, n_new, n_head, block_size, seed=0, temperature=1.0):
    # sample some text, just to look at what the model learned
    rng = np.random.default_rng(seed)
    ids = list(tok.encode(prompt))
    for _ in range(n_new):
        ctx = np.array(ids[-block_size:])[None]
        logits, _ = forward(params, ctx, n_head)
        z = logits[0, -1].astype(np.float64) / temperature
        probs = np.exp(z - z.max())
        probs /= probs.sum()
        ids.append(int(rng.choice(len(probs), p=probs)))
    return tok.decode(ids)
