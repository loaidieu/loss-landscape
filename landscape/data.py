"""Datasets: MNIST (IDX files), a UCI-digits stand-in, and a fixed text corpus.

Every random choice (train/val split, evaluation subsets, evaluation windows)
takes an explicit seed so the evaluation sets are identical across runs.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte",
    "train_y": "train-labels-idx1-ubyte",
    "test_x": "t10k-images-idx3-ubyte",
    "test_y": "t10k-labels-idx1-ubyte",
}


# --------------------------------------------------------------------------- #
# Image classification
# --------------------------------------------------------------------------- #
def _read_idx(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def _find(root, stem):
    for name in (stem, stem + ".gz"):
        p = Path(root) / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{stem}[.gz] not found in {root}. Run `python scripts/fetch_mnist.py` "
        f"or place the four MNIST IDX files there.")


def load_mnist(root=DATA_DIR / "mnist"):
    """Return (X_train, y_train, X_test, y_test); X in [0, 1], shape (N, 784)."""
    root = Path(root)
    npz = root / "mnist.npz"
    if npz.exists():  # keras-style archive
        with np.load(npz) as z:
            xtr, ytr, xte, yte = z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    else:
        xtr = _read_idx(_find(root, MNIST_FILES["train_x"]))
        ytr = _read_idx(_find(root, MNIST_FILES["train_y"]))
        xte = _read_idx(_find(root, MNIST_FILES["test_x"]))
        yte = _read_idx(_find(root, MNIST_FILES["test_y"]))
    f = lambda x: (x.reshape(len(x), -1).astype(np.float32) / 255.0)
    return f(xtr), ytr.astype(np.int64), f(xte), yte.astype(np.int64)


def load_uci_digits(path=DATA_DIR / "uci_digits.csv.gz"):
    """UCI optical-recognition digits (8x8, 1,797 images). Development stand-in."""
    d = np.loadtxt(gzip.open(path, "rt"), delimiter=",")
    return (d[:, :-1] / 16.0).astype(np.float32), d[:, -1].astype(np.int64)


def classification_splits(name, n_val, seed=0):
    """Fixed train / val (/ test) split, standardized with training statistics."""
    rng = np.random.default_rng(seed)
    if name == "mnist":
        X, y, Xte, yte = load_mnist()
    elif name == "digits":
        X, y = load_uci_digits()
        Xte = yte = None
    else:
        raise ValueError(name)
    perm = rng.permutation(len(X))
    va, tr = perm[:n_val], perm[n_val:]
    mu, sd = X[tr].mean(), X[tr].std()  # global scalar standardization
    z = lambda a: ((a - mu) / sd).astype(np.float32)
    out = {"train": (z(X[tr]), y[tr]), "val": (z(X[va]), y[va])}
    if Xte is not None:
        out["test"] = (z(Xte), yte)
    return out


def fixed_subset(X, y, size, seed):
    if size is None or size >= len(X):
        return X, y
    idx = np.sort(np.random.default_rng(seed).choice(len(X), size, replace=False))
    return X[idx], y[idx]


# --------------------------------------------------------------------------- #
# Character-level text
# --------------------------------------------------------------------------- #
class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def text_splits(path=DATA_DIR / "opticks.txt", val_frac=0.1):
    """Contiguous split: first (1 - val_frac) of the characters train, rest val."""
    text = Path(path).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    n_tr = int(len(ids) * (1 - val_frac))
    return tok, ids[:n_tr], ids[n_tr:]


def sample_windows(ids, n, T, rng):
    """``n`` random windows of length T+1 (inputs = [:, :-1], targets = [:, 1:])."""
    starts = rng.integers(0, len(ids) - T - 1, size=n)
    return np.stack([ids[s:s + T + 1] for s in starts])


def fixed_windows(ids, n, T, seed):
    return sample_windows(ids, n, T, np.random.default_rng(seed))
