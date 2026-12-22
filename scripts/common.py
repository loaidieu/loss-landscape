"""Small helpers for the scripts.

A checkpoint is given as "run" or "run@index", e.g.
    runs/mnist_mlp_sb_wd      the last checkpoint of that run
    runs/mnist_mlp_sb_wd@5    checkpoint 5 (epoch 5 for the MLP, step 5 for the transformer)
"""
from pathlib import Path

from landscape import runs


def parse_ref(ref):
    # "runs/foo" -> (Path("runs/foo"), -1),  "runs/foo@12" -> (Path("runs/foo"), 12)
    run, _, index = ref.partition("@")
    return Path(run), (int(index) if index else -1)


def load_ref(ref):
    # returns config, params, run folder, checkpoint index
    run_dir, index = parse_ref(ref)
    return runs.read_config(run_dir), runs.load_checkpoint(run_dir, index), run_dir, index


def checkpoint_label(cfg, index, run_dir):
    # e.g. "epoch 30" or "step 3000"
    if index == -1:
        index = runs.last_index(run_dir)
    if cfg["model"] == "mlp" and not cfg.get("iters_per_ckpt"):
        return f"epoch {index}"
    return f"step {index}"
