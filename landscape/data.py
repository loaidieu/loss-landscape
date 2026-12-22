"""Datasets: MNIST, the small UCI digits set (only for quick tests), and a text file.

Every random choice here (train/val split, evaluation subsets, evaluation windows)
takes a fixed seed, so all runs are evaluated on exactly the same data.
"""
import gzip
from pathlib import Path

import numpy as np

from .paths import DATA_DIR

MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte",
    "train_y": "train-labels-idx1-ubyte",
    "test_x": "t10k-images-idx3-ubyte",
    "test_y": "t10k-labels-idx1-ubyte",
}


def read_idx(path):
    # the IDX format of the MNIST files: a magic number, the sizes, then the raw bytes
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    ndim = int.from_bytes(raw[0:4], "big") & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def find_file(folder, name):
    for candidate in [name, name + ".gz"]:
        path = Path(folder) / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"{name}[.gz] not found in {folder}. "
                            "Run `python3 -m scripts.train.fetch_mnist` first.")


def load_mnist(folder=DATA_DIR / "mnist"):
    """Returns X_train, y_train, X_test, y_test with X in [0, 1] and shape (N, 784)."""
    folder = Path(folder)
    if (folder / "mnist.npz").exists():  # keras-style file also works
        with np.load(folder / "mnist.npz") as z:
            xtr, ytr, xte, yte = z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    else:
        xtr = read_idx(find_file(folder, MNIST_FILES["train_x"]))
        ytr = read_idx(find_file(folder, MNIST_FILES["train_y"]))
        xte = read_idx(find_file(folder, MNIST_FILES["test_x"]))
        yte = read_idx(find_file(folder, MNIST_FILES["test_y"]))
    xtr = xtr.reshape(len(xtr), -1).astype(np.float32) / 255.0
    xte = xte.reshape(len(xte), -1).astype(np.float32) / 255.0
    return xtr, ytr.astype(np.int64), xte, yte.astype(np.int64)


def load_uci_digits(path=DATA_DIR / "uci_digits.csv.gz"):
    # 1,797 8x8 digit images. We only used these to debug the pipeline quickly.
    d = np.loadtxt(gzip.open(path, "rt"), delimiter=",")
    return (d[:, :-1] / 16.0).astype(np.float32), d[:, -1].astype(np.int64)


def classification_splits(name, n_val, seed=0):
    """Fixed train / val (/ test) split, standardized with the training mean and std."""
    rng = np.random.default_rng(seed)
    if name == "mnist":
        X, y, X_test, y_test = load_mnist()
    elif name == "digits":
        X, y = load_uci_digits()
        X_test = y_test = None
    else:
        raise ValueError(f"unknown dataset {name}")

    perm = rng.permutation(len(X))
    val, train = perm[:n_val], perm[n_val:]
    mu, sd = X[train].mean(), X[train].std()  # one scalar mean and std for all pixels

    def standardize(a):
        return ((a - mu) / sd).astype(np.float32)

    out = {"train": (standardize(X[train]), y[train]), "val": (standardize(X[val]), y[val])}
    if X_test is not None:
        out["test"] = (standardize(X_test), y_test)
    return out


def fixed_subset(X, y, size, seed):
    if size is None or size >= len(X):
        return X, y
    idx = np.sort(np.random.default_rng(seed).choice(len(X), size, replace=False))
    return X[idx], y[idx]


class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, s):
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def text_splits(path=DATA_DIR / "opticks.txt", val_frac=0.1):
    # the first 90% of the characters are training data, the last 10% validation
    text = Path(path).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    n_train = int(len(ids) * (1 - val_frac))
    return tok, ids[:n_train], ids[n_train:]


def sample_windows(ids, n, T, rng):
    # n random windows of T+1 characters: inputs are w[:, :-1], targets w[:, 1:]
    starts = rng.integers(0, len(ids) - T - 1, size=n)
    return np.stack([ids[s:s + T + 1] for s in starts])


def fixed_windows(ids, n, T, seed):
    return sample_windows(ids, n, T, np.random.default_rng(seed))
