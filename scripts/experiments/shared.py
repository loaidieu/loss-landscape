"""Code used by more than one experiment script."""
import numpy as np

from landscape import directions as D
from landscape import surfaces
from landscape.results import load_result, save_result


def cached_random_plane(out, ref, params, spec, evaluate, norm, half_range, n, seed=0):
    """2-D slice on the plane of the two random directions of `seed`, normalized with `norm`,
    on an n x n grid over [-half_range, half_range]^2.

    Cached in results/<tag>/grid_<norm>_r<half_range>_n<n>.npz (delete it to recompute).
    """
    cache = out / f"grid_{norm}_r{half_range}_n{n}.npz"
    if cache.exists():
        return load_result(cache)[1]
    d1, d2 = D.random_directions(params, spec, seed=seed, norm=norm)
    xs = np.linspace(-half_range, half_range, n)
    grid = surfaces.slice_2d(evaluate, params, d1, d2, xs, xs)
    save_result(cache, dict(ref=ref, norm=norm, range=half_range, n=n), **grid)
    return grid
