"""Rebuild the data, the loss and the gradient of a run from its config.json.

This way every analysis uses exactly the same evaluation data as the training log:
    MLP          5,000 train + 5,000 validation images (seeds eval_seed and eval_seed + 1)
    transformer  128 windows of 64 characters from each split
"""
from functools import lru_cache

import numpy as np

from . import data
from . import params as P
from .models import mlp
from .models import transformer as tfm
from .paths import PROJECT_ROOT


# loading MNIST takes a second, so keep the splits in memory
@lru_cache(maxsize=4)
def cached_classification_splits(name, n_val, seed):
    return data.classification_splits(name, n_val, seed)


@lru_cache(maxsize=2)
def cached_text_splits(path, val_frac):
    return data.text_splits(PROJECT_ROOT / path, val_frac)


def load_data(cfg):
    """The full "train" / "val" data and the fixed "train_eval" / "val_eval" subsets."""
    if cfg["model"] == "mlp":
        splits = cached_classification_splits(cfg["data"], cfg["n_val"], cfg["split_seed"])
        out = dict(splits)
        out["train_eval"] = data.fixed_subset(*splits["train"], cfg["eval_size"], cfg["eval_seed"])
        out["val_eval"] = data.fixed_subset(*splits["val"], cfg["eval_size"], cfg["eval_seed"] + 1)
        return out

    tok, train, val = cached_text_splits(cfg["text_path"], cfg["val_frac"])
    T = cfg["model_cfg"]["block_size"]
    n = cfg["eval_windows"]
    return {
        "tokenizer": tok,
        "train": train,
        "val": val,
        "train_eval": data.fixed_windows(train, n, T, cfg["eval_seed"]),
        "val_eval": data.fixed_windows(val, n, T, cfg["eval_seed"] + 1),
    }


def spec(cfg, params):
    # filter axis of every tensor (see params.py)
    if cfg["model"] == "mlp":
        return mlp.spec(params)
    return tfm.spec(params)


def eval_fn(cfg, which=("train", "val")):
    """f(params) -> {"train_loss", "train_acc", "val_loss", "val_acc"} on the fixed subsets."""
    d = load_data(cfg)

    def f(params):
        out = {}
        for split in which:
            if cfg["model"] == "mlp":
                X, y = d[split + "_eval"]
                loss, acc = mlp.evaluate(params, X, y)
            else:
                loss, acc = tfm.evaluate(params, d[split + "_eval"], cfg["model_cfg"]["n_head"])
            out[split + "_loss"] = loss
            out[split + "_acc"] = acc
        return out

    return f


def grad_fn(cfg, which="train"):
    """g(params) -> exact float64 gradient of the loss on one fixed subset."""
    d = load_data(cfg)
    if cfg["model"] == "mlp":
        X, y = d[which + "_eval"]
        X = X.astype(np.float64)
        return lambda params: mlp.loss_and_grad(P.astype(params, np.float64), X, y)[1]

    windows = d[which + "_eval"]
    n_head = cfg["model_cfg"]["n_head"]
    return lambda params: tfm.loss_and_grad(P.astype(params, np.float64), windows, n_head)[1]
