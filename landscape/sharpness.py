"""Sharpness numbers for one trained model (used by the batch-size experiments)."""
import numpy as np

from . import directions as D
from . import hessian
from . import params as P
from . import runs, tasks


def sharpness_summary(run_dir, k=10):
    """For the last checkpoint of a run: weight norm, train/val loss and accuracy,
    and the mean (and s.d.) of d^T H d of the training loss over k random directions
    (seeds 0..k-1), both raw ("none") and filter-normalized."""
    cfg = runs.read_config(run_dir)
    params = runs.load_checkpoint(run_dir)
    spec = tasks.spec(cfg, params)
    grad_fn = tasks.grad_fn(cfg)

    out = {"wnorm": P.weight_norm(params, spec)}
    out.update(tasks.eval_fn(cfg)(params))
    for norm in ["none", "filter"]:
        kappas = []
        for seed in range(k):
            d = D.random_directions(params, spec, seed=seed, n=1, norm=norm)[0]
            kappas.append(hessian.directional_curvature(grad_fn, params, d))
        out["k_" + norm] = float(np.mean(kappas))
        out["k_" + norm + "_sd"] = float(np.std(kappas))
    return out
