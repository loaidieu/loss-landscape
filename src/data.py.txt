# src/data.py
import torch, numpy as np
from torchvision import datasets, transforms

def get_mnist(n_eval=2000, seed=0):
    tf = transforms.ToTensor()
    tr = datasets.MNIST("data", train=True, download=True, transform=tf)
    va = datasets.MNIST("data", train=False, download=True, transform=tf)
    g = np.random.RandomState(seed)
    tr_idx = g.choice(len(tr), n_eval, replace=False)
    va_idx = g.choice(len(va), n_eval, replace=False)
    def stack(ds, idx):
        x = torch.stack([ds[i][0] for i in idx]).view(len(idx), -1)
        y = torch.tensor([ds[i][1] for i in idx])
        return x, y
    return tr, stack(tr, tr_idx), stack(va, va_idx)  # train set đầy đủ, eval_train, eval_val