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