"""Saving and loading experiment results.

Each experiment writes into results/<tag>/, e.g. results/mnist/E2_slices/. A result file
is an .npz with the arrays, plus a JSON string "__meta__" with the settings used.
"""
import json
from pathlib import Path

import numpy as np

from .paths import RESULTS_DIR


def results_dir(tag):
    return RESULTS_DIR / tag


def save_result(path, meta, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)


def load_result(path):
    # returns (meta, arrays)
    with np.load(path) as z:
        meta = json.loads(str(z["__meta__"]))
        arrays = {k: z[k] for k in z.files if k != "__meta__"}
    return meta, arrays


def load_meta(path):
    # only the settings, or {} if the file isn't there yet
    if not Path(path).exists():
        return {}
    return load_result(path)[0]
