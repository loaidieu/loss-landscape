"""Correctness checks for directions, slices, interpolation and projections."""
import numpy as np

from landscape import directions as D
from landscape import params as P
from landscape import runs
from landscape import surfaces as S
from landscape.models import mlp


def _toy_mlp(seed=0):
    rng = np.random.default_rng(seed)
    p = P.astype(mlp.init((6, 9, 8, 4), seed=seed), np.float64)
    p = {k: v + 0.05 * rng.standard_normal(v.shape) for k, v in p.items()}
    X, y = rng.standard_normal((50, 6)), rng.integers(0, 4, 50)
    ev = lambda q: dict(zip(("loss", "acc"), mlp.evaluate(q, X, y)))
    return p, mlp.spec(p), ev


def test_filter_layer_global_norms():
    p, spec, _ = _toy_mlp()
    rng = np.random.default_rng(0)
    d = D.random_direction(p, rng)
    f = D.normalize_direction(d, p, spec, "filter", "zero")
    for k in p:
        if spec[k] is None:
            assert np.all(f[k] == 0)
        else:  # every column has the norm of the corresponding weight column
            assert np.allclose(np.linalg.norm(f[k], axis=0), np.linalg.norm(p[k], axis=0))
    lay = D.normalize_direction(d, p, spec, "layer", "zero")
    for k in p:
        if spec[k] is not None:
            assert np.isclose(np.linalg.norm(lay[k]), np.linalg.norm(p[k]))
    g = D.normalize_direction(d, p, spec, "global", "include")
    assert np.isclose(P.norm(g), P.norm(p))
    fi = D.normalize_direction(d, p, spec, "filter", "include")
    assert np.allclose(np.abs(fi["b0"]), np.abs(p["b0"]))


def test_same_seed_same_raw_direction():
    p, spec, _ = _toy_mlp()
    a = D.random_directions(p, spec, seed=7, norm="none", one_d="include")
    b = D.random_directions(p, spec, seed=7, norm="none", one_d="include")
    assert all(np.array_equal(a[0][k], b[0][k]) for k in p)
    assert abs(P.cosine(a[0], a[1])) < 0.5


def test_directions_independent_of_init_stream():
    """Regression: direction seed s must not reproduce the init draws of seed s."""
    for s in range(3):
        p = mlp.init((30, 40, 10), seed=s)
        (d,) = D.random_directions(p, mlp.spec(p), seed=s, n=1, norm="none", one_d="zero")
        assert abs(P.cosine(D.mask_1d(d, mlp.spec(p)), D.mask_1d(p, mlp.spec(p)))) < 0.05


def test_slice_center_and_interpolation_endpoints():
    p, spec, ev = _toy_mlp()
    q, *_ = _toy_mlp(seed=1)
    d1, d2 = D.random_directions(p, spec, seed=0)
    grid = S.slice_2d(ev, p, d1, d2, np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), verbose=False)
    assert np.isclose(grid["loss"][2, 2], ev(p)["loss"], rtol=0, atol=1e-12)
    r = S.interpolate(ev, p, q, np.array([0.0, 1.0]))
    assert np.isclose(r["loss"][0], ev(p)["loss"]) and np.isclose(r["loss"][1], ev(q)["loss"])
    # 1-D slice along d1 equals the beta = 0 row of the 2-D slice
    one = S.slice_1d(ev, p, d1, np.linspace(-1, 1, 5))
    assert np.allclose(one["loss"], grid["loss"][2])


def test_filter_normalization_exact_on_scale_invariant_model():
    """Toy loss that depends on each column of W only through its direction (the
    BatchNorm situation). Rescaling columns leaves the function unchanged; the
    filter-normalized slice must be unchanged too, while raw slices change."""
    rng = np.random.default_rng(0)
    W = rng.standard_normal((10, 5))
    T = rng.standard_normal((10, 5))
    spec = {"W": 1}  # the columns of W are the filters

    def loss(p):
        Wn = p["W"] / np.linalg.norm(p["W"], axis=0, keepdims=True)
        return {"loss": float(np.sum((Wn - T) ** 2))}

    c = np.exp(rng.uniform(-2, 2, size=5))
    p1, p2 = {"W": W}, {"W": W * c}
    assert np.isclose(loss(p1)["loss"], loss(p2)["loss"])
    alphas = np.linspace(-1, 1, 11)
    curves = {}
    for norm in ("none", "filter"):
        (d1,) = D.random_directions(p1, spec, seed=3, n=1, norm=norm)
        (d2,) = D.random_directions(p2, spec, seed=3, n=1, norm=norm)
        curves[norm] = (S.slice_1d(loss, p1, d1, alphas)["loss"], S.slice_1d(loss, p2, d2, alphas)["loss"])
    assert np.allclose(*curves["filter"], atol=1e-10)
    assert not np.allclose(*curves["none"], atol=1e-3)


def test_mlp_neuron_rescaling():
    """ReLU symmetry: function preserved. Uniform per-layer rescaling -> filter and
    layer normalized slices are exactly invariant; per-neuron rescaling breaks
    exact invariance (the outgoing side is not normalized)."""
    p, spec, ev = _toy_mlp()
    alphas = np.linspace(-1, 1, 9)
    uni = mlp.rescale_neurons(p, 0, np.full(9, 5.0))
    rng = np.random.default_rng(0)
    per = mlp.rescale_neurons(p, 0, np.exp(rng.uniform(-1.5, 1.5, 9)))
    for q in (uni, per):
        assert np.isclose(ev(q)["loss"], ev(p)["loss"], atol=1e-12)

    def curve(q, norm):
        (d,) = D.random_directions(q, spec, seed=1, n=1, norm=norm)
        return S.slice_1d(ev, q, d, alphas)["loss"]

    for norm in ("filter", "layer"):
        assert np.allclose(curve(p, norm), curve(uni, norm), atol=1e-10)
    assert not np.allclose(curve(p, "none"), curve(uni, "none"), atol=1e-3)
    assert not np.allclose(curve(p, "filter"), curve(per, "filter"), atol=1e-6)


def test_pca_recovers_planar_trajectory():
    p, spec, _ = _toy_mlp()
    rng = np.random.default_rng(0)
    u, v = D.random_directions(p, spec, seed=5, norm="none", one_d="zero")
    coords = rng.standard_normal((20, 2))
    traj = [P.lincomb(p, list(c), [u, v]) for c in coords]
    dirs, evr = D.pca_directions(traj, p, spec, center_rows=False)
    assert evr[:2].sum() > 1 - 1e-10
    xy, rel = D.project(traj, p, dirs)
    assert rel.max() < 1e-8
    # projection with the generating (non-orthogonal) directions recovers coords exactly
    xy2, rel2 = D.project(traj, p, [u, v])
    assert np.allclose(xy2, coords) and rel2.max() < 1e-8


def test_param_flatten_roundtrip(tmp_path):
    p, *_ = _toy_mlp()
    assert all(np.array_equal(p[k], v) for k, v in P.unflatten(P.flatten(p), p).items())
    runs.save_params(tmp_path / "c.npz", p, epoch=3)
    q, meta = runs.load_params(tmp_path / "c.npz")
    assert meta["epoch"] == 3 and all(np.array_equal(p[k], q[k]) for k in p)


def test_curvature_matches_second_difference():
    """d^T H d from gradient differences must equal the second derivative of the
    1-D slice, and must not depend on the step (regression: a 1e-4 step picked up
    ReLU on/off switches and was off by >10x)."""
    from landscape import hessian
    p, spec, _ = _toy_mlp()
    rng = np.random.default_rng(3)
    X, y = rng.standard_normal((200, 6)), rng.integers(0, 4, 200)
    g = lambda q: mlp.loss_and_grad(q, X, y)[1]
    f = lambda q: mlp.loss_and_grad(q, X, y)[0]
    (d,) = D.random_directions(p, spec, seed=0, n=1, norm="filter")
    ks = [hessian.directional_curvature(g, p, d, rel_eps=e) for e in (1e-6, 1e-7, 1e-8)]
    assert max(ks) - min(ks) < 1e-5 * abs(np.mean(ks))
    h = 1e-5
    second = (f(P.lincomb(p, [h], [d])) - 2 * f(p) + f(P.lincomb(p, [-h], [d]))) / h ** 2
    assert abs(second - ks[1]) < 1e-3 * abs(ks[1])


def test_curvature_survives_relu_switch_inside_step():
    """Regression: the fixed 1e-7 step was not safe for every model (MNIST MLP, batch
    4096, no weight decay: d^T H d ~ 5e3 instead of ~23). Put one hidden pre-activation
    so close to zero that the 1e-7 step switches the unit off on one side: the fixed
    step must be badly wrong, and the adaptive step must recover the clean value."""
    from landscape import hessian
    p, spec, _ = _toy_mlp()
    rng = np.random.default_rng(3)
    X, y = rng.standard_normal((200, 6)), rng.integers(0, 4, 200)
    g = lambda q: mlp.loss_and_grad(q, X, y)[1]
    (d,) = D.random_directions(p, spec, seed=0, n=1, norm="filter")
    dz = 1e-7 * P.norm(p) / P.norm(d) * float(X[0] @ d["W0"][:, 0])  # change of z_0(x_0) over the step
    p["b0"][0] = 0.3 * abs(dz) - float(X[0] @ p["W0"][:, 0])        # so z_0(x_0) = 0.3 |dz| > 0
    assert 0 < (X[0] @ p["W0"] + p["b0"])[0] < abs(dz)
    k_fixed = hessian.directional_curvature(g, p, d, adaptive=False)             # step 1e-7: crosses
    k_clean = hessian.directional_curvature(g, p, d, rel_eps=1e-9, adaptive=False)  # no crossing
    k_adapt = hessian.directional_curvature(g, p, d)
    assert abs(k_fixed - k_clean) > 10 * abs(k_clean)
    assert abs(k_adapt - k_clean) < 1e-4 * abs(k_clean)


def test_weight_matching_recovers_a_permuted_copy():
    """Shuffling the hidden units of a network keeps its function; weight matching must
    undo the shuffle exactly, and the aligned network must compute the same function."""
    from landscape import alignment as A
    p, _, ev = _toy_mlp()
    rng = np.random.default_rng(5)
    shuffles = [rng.permutation(p[f"W{l}"].shape[1]) for l in range(mlp.n_layers(p) - 1)]
    q = A.apply_permutations(p, shuffles)
    assert any(not np.allclose(p[k], q[k]) for k in p)          # really shuffled
    assert np.isclose(ev(q)["loss"], ev(p)["loss"], rtol=1e-12)   # same function
    perms, _ = A.weight_matching(p, q)
    aligned = A.apply_permutations(q, perms)
    assert all(np.array_equal(p[k], aligned[k]) for k in p)
