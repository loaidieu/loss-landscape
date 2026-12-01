"""Glue: rebuild datasets / fixed evaluation sets / eval functions from a run's config.

A *run directory* contains ``config.json``, ``log.csv`` and checkpoints
``ckpt_XXXXXX.npz`` (step or epoch index; ``ckpt_000000`` is the initialization).
Everything an analysis script needs is derived from ``config.json``, so analyses
always evaluate on exactly the evaluation subsets the training run logged.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import data as dat
from . import params as P
from .models import mlp, transformer as tfm

ROOT = Path(__file__).resolve().parent.parent


def write_config(run_dir, cfg):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def read_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())


def checkpoints(run_dir):
    """Sorted list of (index, path)."""
    ps = sorted(Path(run_dir).glob("ckpt_*.npz"))
    return [(int(p.stem.split("_")[1]), p) for p in ps]


def load_checkpoint(run_dir, index=-1):
    """``index`` = checkpoint index (step/epoch) or -1 for the last one."""
    cks = checkpoints(run_dir)
    path = cks[-1][1] if index == -1 else dict(cks)[index]
    return P.load(path)[0]


def read_log(run_dir):
    with open(Path(run_dir) / "log.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


class Logger:
    def __init__(self, run_dir, fields):
        self.f = open(Path(run_dir) / "log.csv", "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()

    def log(self, **row):
        self.w.writerow(row)
        self.f.flush()


# --------------------------------------------------------------------------- #
# Task definitions
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def _cls_splits(name, n_val, seed):
    return dat.classification_splits(name, n_val, seed)


@lru_cache(maxsize=2)
def _text(path, val_frac):
    return dat.text_splits(ROOT / path, val_frac)


def task(cfg):
    """Return dict with 'train', 'val' (full) and 'train_eval', 'val_eval' (fixed subsets)."""
    if cfg["model"] == "mlp":
        sp = _cls_splits(cfg["data"], cfg["n_val"], cfg["split_seed"])
        out = dict(sp)
        out["train_eval"] = dat.fixed_subset(*sp["train"], cfg["eval_size"], cfg["eval_seed"])
        out["val_eval"] = dat.fixed_subset(*sp["val"], cfg["eval_size"], cfg["eval_seed"] + 1)
        return out
    tok, tr, va = _text(cfg["text_path"], cfg["val_frac"])
    T = cfg["model_cfg"]["block_size"]
    return {"tokenizer": tok, "train": tr, "val": va,
            "train_eval": dat.fixed_windows(tr, cfg["eval_windows"], T, cfg["eval_seed"]),
            "val_eval": dat.fixed_windows(va, cfg["eval_windows"], T, cfg["eval_seed"] + 1)}


def spec(cfg, params):
    return mlp.spec(params) if cfg["model"] == "mlp" else tfm.spec(params)


def eval_fn(cfg, which=("train", "val")):
    """eval(params) -> {'train_loss', 'train_acc', 'val_loss', 'val_acc'} on the fixed subsets."""
    t = task(cfg)
    if cfg["model"] == "mlp":
        sets = {w: t[f"{w}_eval"] for w in which}

        def f(p):
            r = {}
            for w, (X, y) in sets.items():
                r[f"{w}_loss"], r[f"{w}_acc"] = mlp.evaluate(p, X, y)
            return r
    else:
        H = cfg["model_cfg"]["n_head"]
        sets = {w: t[f"{w}_eval"] for w in which}

        def f(p):
            r = {}
            for w, win in sets.items():
                r[f"{w}_loss"], r[f"{w}_acc"] = tfm.evaluate(p, win, H)
            return r
    return f


def grad_fn(cfg, which="train"):
    """Exact float64 gradient of the loss on a fixed evaluation subset."""
    t = task(cfg)
    if cfg["model"] == "mlp":
        X, y = t[f"{which}_eval"]
        X = X.astype(np.float64)
        return lambda p: mlp.loss_and_grad(P.astype(p, np.float64), X, y)[1]
    w, H = t[f"{which}_eval"], cfg["model_cfg"]["n_head"]
    return lambda p: tfm.loss_and_grad(P.astype(p, np.float64), w, H)[1]


def weight_norm(params, spec_):
    return float(np.sqrt(sum(np.sum(v.astype(np.float64) ** 2)
                             for k, v in params.items() if not spec_[k].is_1d)))
