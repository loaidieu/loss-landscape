# src/models.py
import torch.nn as nn
def make_mlp(h=128):
  # architecture (h = 128): 784 x 128 -> ReLU -> 128 x 128 -> ReLU -> 128 x 10 -> 10 logits
    return nn.Sequential(nn.Linear(784, h), nn.ReLU(),
                         nn.Linear(h, h), nn.ReLU(),
                         nn.Linear(h, 10))