"""Small pre-LayerNorm, GPT-style character transformer with hand-written backprop.

    x   = tok_emb[idx] + pos_emb[:T]
    for each block:  x = x + Attn(LN1(x));  x = x + MLP(LN2(x))
    logits = LN_f(x) @ head.W + head.b

Causal multi-head self-attention, GELU (tanh approximation) MLP, untied output
head. Loss = mean next-character cross-entropy over all B*T positions.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ..params import ParamSpec

GELU_C = float(np.sqrt(2.0 / np.pi))


@dataclass
class Config:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    d_ff: int = 256

    def to_dict(self):
        return asdict(self)


def init(cfg: Config, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    n = lambda *s, std=0.02: (rng.standard_normal(s) * std).astype(dtype)
    z = lambda *s: np.zeros(s, dtype=dtype)
    o = lambda *s: np.ones(s, dtype=dtype)
    d, f, res_std = cfg.d_model, cfg.d_ff, 0.02 / np.sqrt(2 * cfg.n_layer)
    p = {"tok_emb": n(cfg.vocab_size, d), "pos_emb": n(cfg.block_size, d)}
    for l in range(cfg.n_layer):
        b = f"h{l}."
        p[b + "ln1.g"], p[b + "ln1.b"] = o(d), z(d)
        for m in "qkv":
            p[b + f"attn.W{m}"], p[b + f"attn.b{m}"] = n(d, d), z(d)
        p[b + "attn.Wo"], p[b + "attn.bo"] = n(d, d, std=res_std), z(d)
        p[b + "ln2.g"], p[b + "ln2.b"] = o(d), z(d)
        p[b + "mlp.W1"], p[b + "mlp.b1"] = n(d, f), z(f)
        p[b + "mlp.W2"], p[b + "mlp.b2"] = n(f, d, std=res_std), z(d)
    p["lnf.g"], p["lnf.b"] = o(d), z(d)
    p["head.W"], p["head.b"] = n(d, cfg.vocab_size), z(cfg.vocab_size)
    return p


def spec(params):
    s = {}
    for k in params:
        leaf = k.split(".")[-1]
        if k in ("tok_emb", "pos_emb"):
            s[k] = ParamSpec("embed", 0)
        elif leaf.startswith("W"):
            s[k] = ParamSpec("weight", 1)
        elif leaf == "g":
            s[k] = ParamSpec("norm_gain")
        elif ".ln" in "." + k and leaf == "b":
            s[k] = ParamSpec("norm_bias")
        else:
            s[k] = ParamSpec("bias")
    return s


# --------------------------------------------------------------------------- #
# Building blocks: forward returns (out, cache); backward returns grads
# --------------------------------------------------------------------------- #
def _ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd)


def _ln_bwd(dy, g, cache):
    xhat, rstd = cache
    D = xhat.shape[-1]
    dg = (dy * xhat).reshape(-1, D).sum(0)
    db = dy.reshape(-1, D).sum(0)
    dxh = dy * g
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True) - xhat * (dxh * xhat).mean(-1, keepdims=True))
    return dx, dg, db


def _attn_fwd(h, p, pre, H, mask):
    B, T, D = h.shape
    dh = D // H
    split = lambda t: t.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    q = split(h @ p[pre + "Wq"] + p[pre + "bq"])
    k = split(h @ p[pre + "Wk"] + p[pre + "bk"])
    v = split(h @ p[pre + "Wv"] + p[pre + "bv"])
    s = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(dh))
    s = np.where(mask[:T, :T], -np.inf, s)
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    P = e / e.sum(-1, keepdims=True)
    o = (P @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
    out = o @ p[pre + "Wo"] + p[pre + "bo"]
    return out, (h, q, k, v, P, o)


def _attn_bwd(dout, p, pre, cache, H, g):
    h, q, k, v, P, o = cache
    B, T, D = h.shape
    dh = D // H
    split = lambda t: t.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    merge = lambda t: t.transpose(0, 2, 1, 3).reshape(B, T, D)
    d2 = dout.reshape(-1, D)
    g[pre + "Wo"] = o.reshape(-1, D).T @ d2
    g[pre + "bo"] = d2.sum(0)
    do = split(dout @ p[pre + "Wo"].T)
    dP = do @ v.transpose(0, 1, 3, 2)
    dv = P.transpose(0, 1, 3, 2) @ do
    ds = P * (dP - (dP * P).sum(-1, keepdims=True)) * (1.0 / np.sqrt(dh))
    dq, dk = ds @ k, ds.transpose(0, 1, 3, 2) @ q
    h2 = h.reshape(-1, D)
    dh_in = 0.0
    for m, dm in (("q", dq), ("k", dk), ("v", dv)):
        dm = merge(dm)
        g[pre + f"W{m}"] = h2.T @ dm.reshape(-1, D)
        g[pre + f"b{m}"] = dm.reshape(-1, D).sum(0)
        dh_in = dh_in + dm @ p[pre + f"W{m}"].T
    return dh_in


def _mlp_fwd(h, p, pre):
    u = h @ p[pre + "W1"] + p[pre + "b1"]
    t = np.tanh(GELU_C * (u + 0.044715 * u ** 3))
    a = 0.5 * u * (1.0 + t)
    return a @ p[pre + "W2"] + p[pre + "b2"], (h, u, t, a)


def _mlp_bwd(dm, p, pre, cache, g):
    h, u, t, a = cache
    D, F = h.shape[-1], u.shape[-1]
    g[pre + "W2"] = a.reshape(-1, F).T @ dm.reshape(-1, D)
    g[pre + "b2"] = dm.reshape(-1, D).sum(0)
    da = dm @ p[pre + "W2"].T
    du = da * (0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * GELU_C * (1.0 + 3 * 0.044715 * u * u))
    g[pre + "W1"] = h.reshape(-1, D).T @ du.reshape(-1, F)
    g[pre + "b1"] = du.reshape(-1, F).sum(0)
    return du @ p[pre + "W1"].T


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _n_layer(params):
    return sum(k.endswith("ln1.g") for k in params)


def _mask(T):
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def forward(params, idx, n_head, cache=False):
    B, T = idx.shape
    L, mask = _n_layer(params), _mask(T)
    x = params["tok_emb"][idx] + params["pos_emb"][:T][None]
    caches = []
    for l in range(L):
        b = f"h{l}."
        h1, c1 = _ln_fwd(x, params[b + "ln1.g"], params[b + "ln1.b"])
        a, ca = _attn_fwd(h1, params, b + "attn.", n_head, mask)
        x = x + a
        h2, c2 = _ln_fwd(x, params[b + "ln2.g"], params[b + "ln2.b"])
        m, cm = _mlp_fwd(h2, params, b + "mlp.")
        x = x + m
        if cache:
            caches.append((c1, ca, c2, cm))
    xf, cf = _ln_fwd(x, params["lnf.g"], params["lnf.b"])
    logits = xf @ params["head.W"] + params["head.b"]
    return logits, ((idx, caches, xf, cf) if cache else None)


def _ce(logits, targets):
    V = logits.shape[-1]
    z = logits.reshape(-1, V).astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    t = targets.reshape(-1)
    return lp, t


def loss_and_grad(params, windows, n_head):
    idx, targets = windows[:, :-1], windows[:, 1:]
    logits, (idx, caches, xf, cf) = forward(params, idx, n_head, cache=True)
    B, T, V = logits.shape
    lp, t = _ce(logits, targets)
    N = len(t)
    loss = float(-lp[np.arange(N), t].mean())
    dl = np.exp(lp)
    dl[np.arange(N), t] -= 1.0
    dl = (dl / N).astype(logits.dtype).reshape(B, T, V)
    g = {}
    D = xf.shape[-1]
    g["head.W"] = xf.reshape(-1, D).T @ dl.reshape(-1, V)
    g["head.b"] = dl.reshape(-1, V).sum(0)
    dx, g["lnf.g"], g["lnf.b"] = _ln_bwd(dl @ params["head.W"].T, params["lnf.g"], cf)
    for l in reversed(range(len(caches))):
        b = f"h{l}."
        c1, ca, c2, cm = caches[l]
        dh2 = _mlp_bwd(dx, params, b + "mlp.", cm, g)
        dxm, g[b + "ln2.g"], g[b + "ln2.b"] = _ln_bwd(dh2, params[b + "ln2.g"], c2)
        dx = dx + dxm
        dh1 = _attn_bwd(dx, params, b + "attn.", ca, n_head, g)
        dxa, g[b + "ln1.g"], g[b + "ln1.b"] = _ln_bwd(dh1, params[b + "ln1.g"], c1)
        dx = dx + dxa
    dtok = np.zeros_like(params["tok_emb"])
    np.add.at(dtok, idx.reshape(-1), dx.reshape(-1, D))
    g["tok_emb"] = dtok
    dpos = np.zeros_like(params["pos_emb"])
    dpos[:T] = dx.sum(0)
    g["pos_emb"] = dpos
    return loss, {k: g[k] for k in params}


def evaluate(params, windows, n_head, batch=64):
    tot, correct, N = 0.0, 0, 0
    for i in range(0, len(windows), batch):
        w = windows[i:i + batch]
        logits, _ = forward(params, w[:, :-1], n_head)
        lp, t = _ce(logits, w[:, 1:])
        tot += -lp[np.arange(len(t)), t].sum()
        correct += int((lp.argmax(-1) == t).sum())
        N += len(t)
    return tot / N, correct / N


def rescale_qk(params, layer, factors):
    """Exact symmetry: q_j -> f_j q_j, k_j -> k_j / f_j leaves every score q.k unchanged.
    Acts on *columns* of W_q and W_k, i.e. on whole filters of both matrices."""
    p = {k: v.copy() for k, v in params.items()}
    f = np.asarray(factors, dtype=p[f"h{layer}.attn.Wq"].dtype)
    b = f"h{layer}.attn."
    p[b + "Wq"] *= f[None, :]
    p[b + "bq"] *= f
    p[b + "Wk"] /= f[None, :]
    p[b + "bk"] /= f
    return p


def rescale_vo(params, layer, factors):
    """Exact symmetry: v_j -> f_j v_j and row j of W_o -> row / f_j. Acts on columns
    (filters) of W_v but on *rows* of W_o, i.e. across W_o's filters."""
    p = {k: v.copy() for k, v in params.items()}
    f = np.asarray(factors, dtype=p[f"h{layer}.attn.Wv"].dtype)
    b = f"h{layer}.attn."
    p[b + "Wv"] *= f[None, :]
    p[b + "bv"] *= f
    p[b + "Wo"] /= f[:, None]
    return p


def generate(params, tok, prompt, n_new, n_head, block_size, seed=0, temperature=1.0):
    rng = np.random.default_rng(seed)
    ids = list(tok.encode(prompt))
    for _ in range(n_new):
        ctx = np.array(ids[-block_size:])[None]
        logits, _ = forward(params, ctx, n_head)
        z = logits[0, -1].astype(np.float64) / temperature
        pr = np.exp(z - z.max())
        pr /= pr.sum()
        ids.append(int(rng.choice(len(pr), p=pr)))
    return tok.decode(ids)
