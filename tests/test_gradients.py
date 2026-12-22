"""Finite-difference checks of the hand-written backprop (float64)."""
import numpy as np

from landscape import params as P
from landscape.models import mlp, transformer as tfm


def _directional_check(loss_fn, params, grads, rng, n_dirs=4, eps=1e-6, only=None):
    """Compare <grad, v> with the central difference (L(t+eps v) - L(t-eps v)) / 2eps."""
    errs = []
    for _ in range(n_dirs):
        v = {k: (rng.standard_normal(x.shape) if (only is None or k == only) else np.zeros_like(x))
             for k, x in params.items()}
        fd = (loss_fn(P.lincomb(params, [eps], [v])) - loss_fn(P.lincomb(params, [-eps], [v]))) / (2 * eps)
        an = P.dot(grads, v)
        # mixed tolerance: some gradients are exactly zero (e.g. attention key bias,
        # which shifts every score in a row equally and is removed by softmax)
        errs.append(abs(fd - an) / max(1e-4, abs(fd) + abs(an)))
    return max(errs)


def test_mlp_gradients():
    rng = np.random.default_rng(0)
    p = P.astype(mlp.init((5, 7, 6, 3), seed=1), np.float64)
    p = {k: v + 0.1 * rng.standard_normal(v.shape) for k, v in p.items()}  # nonzero biases
    X, y = rng.standard_normal((13, 5)), rng.integers(0, 3, 13)
    loss, g = mlp.loss_and_grad(p, X, y)
    assert np.isclose(loss, mlp.evaluate(p, X, y)[0])
    f = lambda q: mlp.loss_and_grad(q, X, y)[0]
    for k in p:
        assert _directional_check(f, p, g, rng, only=k) < 1e-6, k
    assert _directional_check(f, p, g, rng) < 1e-6


def test_transformer_gradients():
    rng = np.random.default_rng(0)
    cfg = tfm.Config(vocab_size=11, block_size=8, n_layer=2, n_head=2, d_model=8, d_ff=16)
    p = P.astype(tfm.init(cfg, seed=3), np.float64)
    # move every tensor away from its init (incl. LN gains/biases, zero biases)
    p = {k: v + 0.3 * rng.standard_normal(v.shape) for k, v in p.items()}
    w = rng.integers(0, cfg.vocab_size, size=(3, cfg.block_size + 1))
    loss, g = tfm.loss_and_grad(p, w, cfg.n_head)
    assert np.isclose(loss, tfm.evaluate(p, w, cfg.n_head)[0])
    f = lambda q: tfm.loss_and_grad(q, w, cfg.n_head)[0]
    for k in p:
        assert _directional_check(f, p, g, rng, n_dirs=2, only=k) < 1e-6, k
    # exact symmetry: the key bias adds q.b_k to every score in a row -> softmax removes it
    assert max(np.abs(g[f"h{l}.attn.bk"]).max() for l in range(cfg.n_layer)) < 1e-12
    assert _directional_check(f, p, g, rng) < 1e-6


def test_transformer_attention_symmetries():
    rng = np.random.default_rng(2)
    cfg = tfm.Config(vocab_size=9, block_size=6, n_layer=2, n_head=2, d_model=8, d_ff=8)
    p = P.astype(tfm.init(cfg, seed=0), np.float64)
    p = {k: v + 0.2 * rng.standard_normal(v.shape) for k, v in p.items()}
    w = rng.integers(0, 9, size=(2, 7))
    f = np.exp(rng.uniform(-1.5, 1.5, 8))
    base = tfm.evaluate(p, w, 2)[0]
    assert np.isclose(tfm.evaluate(tfm.rescale_qk(p, 1, f), w, 2)[0], base, atol=1e-12)
    assert np.isclose(tfm.evaluate(tfm.rescale_vo(p, 0, f), w, 2)[0], base, atol=1e-12)


def test_transformer_is_causal():
    """Changing a future token must not change earlier logits."""
    rng = np.random.default_rng(1)
    cfg = tfm.Config(vocab_size=7, block_size=6, n_layer=1, n_head=2, d_model=8, d_ff=8)
    p = P.astype(tfm.init(cfg, seed=0), np.float64)
    idx = rng.integers(0, 7, size=(1, 6))
    a, _ = tfm.forward(p, idx, cfg.n_head)
    idx2 = idx.copy()
    idx2[0, 4] = (idx2[0, 4] + 1) % 7
    b, _ = tfm.forward(p, idx2, cfg.n_head)
    assert np.allclose(a[0, :4], b[0, :4]) and not np.allclose(a[0, 4], b[0, 4])
