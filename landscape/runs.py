"""Training run folders.

Every run lives in runs/<name>/ and has
    config.json        all settings of the run (the analysis rebuilds everything from it)
    log.csv            one row per saved checkpoint (losses, accuracy, weight norm, ...)
    ckpt_XXXXXX.npz    the parameters; XXXXXX is the epoch or step, 000000 is the init
"""
import csv
import json
from pathlib import Path

import numpy as np


def write_config(run_dir, cfg):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def read_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())


def save_params(path, params, **meta):
    # parameter names get a "p::" prefix so they can't clash with __meta__
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"p::{k}": v for k, v in params.items()}
    np.savez(path, **arrays, __meta__=np.array(json.dumps(meta)))


def load_params(path):
    # returns (params, meta)
    with np.load(path) as z:
        params = {k[3:]: z[k] for k in z.files if k.startswith("p::")}
        meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
    return params, meta


def save_checkpoint(run_dir, index, params, **meta):
    save_params(Path(run_dir) / f"ckpt_{index:06d}.npz", params, **meta)


def checkpoints(run_dir):
    # sorted list of (index, path)
    paths = sorted(Path(run_dir).glob("ckpt_*.npz"))
    return [(int(p.stem.split("_")[1]), p) for p in paths]


def load_checkpoint(run_dir, index=-1):
    # index is the epoch or step; -1 means the last checkpoint
    ckpts = checkpoints(run_dir)
    path = ckpts[-1][1] if index == -1 else dict(ckpts)[index]
    return load_params(path)[0]


def last_index(run_dir):
    return checkpoints(run_dir)[-1][0]


class Logger:
    # writes one row of log.csv per call
    def __init__(self, run_dir, fields):
        self.file = open(Path(run_dir) / "log.csv", "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()

    def log(self, **row):
        self.writer.writerow(row)
        self.file.flush()


def read_log(run_dir):
    # log.csv as {column: array}
    with open(Path(run_dir) / "log.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
