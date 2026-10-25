# src/directions.py
import torch

def random_direction(model, seed):
    """random Gaussian direction, each with the same shape as the corresponding parameter."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(p.shape, generator=g) for p in model.parameters()]

def normalize_direction(direction, model, mode="filter", zero_1d=True):
    """
    normalize direction to have the same norm as the corresponding parameter.
    mode: "none" | "layer" | "filter"
    zero_1d: set direction to 0 for 1D parameters (biases), as done in the paper for biases/BN.
    """
    out = []
    for d, p in zip(direction, model.parameters()):
        d = d.clone()
        p = p.detach()
        if p.dim() <= 1 and zero_1d:
            d.zero_()
        elif mode == "filter" and p.dim() >= 2:
            for d_f, p_f in zip(d, p):              # each filter in conv layer, or each row in linear layer
                d_f.mul_(p_f.norm() / (d_f.norm() + 1e-10))
        elif mode == "layer":
            d.mul_(p.norm() / (d.norm() + 1e-10))
        # mode == "none": remains unchanged
        out.append(d)
    return out

def to_vector(direction):
    """List tensor -> vector 1D."""
    return torch.cat([d.flatten() for d in direction])

def make_directions(model, mode="filter", seed=0):
    """Return (delta, eta) as two 1D vectors, independent of each other."""
    delta = normalize_direction(random_direction(model, seed),     model, mode)
    eta   = normalize_direction(random_direction(model, seed + 1), model, mode)
    return to_vector(delta), to_vector(eta)