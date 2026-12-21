"""Helpers for summarizing results over the training seeds.

Seed 0 has no suffix. Seeds 1 and 2 add "_seed<s>" to the run folder and to the result
tag, e.g. runs/mnist_mlp_sb_wd_seed2 and results/mnist/E2b_trainval_seed2/.
"""
import json

import numpy as np

from landscape.paths import RESULTS_DIR
from landscape.results import load_result

SEEDS = (0, 1, 2)


def seed_suffix(seed):
    return "" if seed == 0 else f"_seed{seed}"


def mean_sd(values):
    # mean and s.d. over seeds, skipping NaN (e.g. a Lanczos run that didn't converge)
    v = np.asarray(values, dtype=float)
    ok = v[np.isfinite(v)]
    return {
        "mean": float(ok.mean()) if len(ok) else float("nan"),
        "sd": float(ok.std(ddof=1)) if len(ok) > 1 else 0.0,
        "n": int(len(ok)),
        "values": v.tolist(),
    }


def load_if_exists(rel):
    # (meta, arrays) of results/<rel>, or (None, None) if the file doesn't exist
    path = RESULTS_DIR / rel
    if not path.exists():
        return None, None
    return load_result(path)


class SummaryTable:
    """Collects the summary as a nested dict (summary.json) and as lines of text (summary.txt)."""

    def __init__(self):
        self.summary = {}
        self.lines = []

    def section(self, title):
        self.lines.append(f"== {title}")

    def note(self, text):
        self.lines.append(text)

    def row(self, name, stats, fmt="{:.3g}"):
        values = ", ".join(fmt.format(x) for x in stats["values"])
        missing = "" if stats["n"] == len(stats["values"]) else f"   (n = {stats['n']})"
        self.lines.append(f"{name:58s} {fmt.format(stats['mean'])} ± {fmt.format(stats['sd'])}   "
                          f"[{values}]{missing}")

    def write(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(self.summary, indent=1))
        (out_dir / "summary.txt").write_text("\n".join(self.lines) + "\n")
