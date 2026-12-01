"""Shared CLI helpers for the experiment scripts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from landscape import experiment as E  # noqa: E402


def parse_ref(ref):
    """'runs/foo' -> (run_dir, -1 = last checkpoint);  'runs/foo@12' -> (run_dir, 12)."""
    run, _, idx = ref.partition("@")
    return Path(run), (int(idx) if idx else -1)


def load_ref(ref):
    run, idx = parse_ref(ref)
    cfg = E.read_config(run)
    return cfg, E.load_checkpoint(run, idx), run, idx


def ckpt_label(cfg, idx, run):
    if idx == -1:
        idx = E.checkpoints(run)[-1][0]
    unit = "epoch" if cfg["model"] == "mlp" and not cfg.get("iters_per_ckpt") else "step"
    return f"{unit} {idx}"
