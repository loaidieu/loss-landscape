# src/landscape.py  
import torch, torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

@torch.no_grad()
def eval_loss(model, subset):
    model.eval()
    x, y = subset
    return F.cross_entropy(model(x), y).item()

def get_weights(model):
    return parameters_to_vector(model.parameters()).detach().clone()

def set_weights(model, vec):
    vector_to_parameters(vec, model.parameters())

def slice_2d(model, theta, delta, eta, alphas, betas, subsets):
    """subsets: dict of name -> (x, y)"""
    grids = {k: np.zeros((len(betas), len(alphas))) for k in subsets}
    for j, b in enumerate(betas):
        for i, a in enumerate(alphas):
            set_weights(model, theta + a * delta + b * eta)
            for k, s in subsets.items():
                grids[k][j, i] = eval_loss(model, s)
    set_weights(model, theta)            # return model to original weights
    return grids