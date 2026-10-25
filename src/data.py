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
        x = torch.stack([ds[i][0] for i in idx]).view(len(idx), -1) # ds[i][0] is an image with shape (1,28,28) -> stack returns 
        # train set with shape (2000,1,28,28) -> view returns (2000, 1x28x28 = 784)
        # eval set with shape (10000,1,28,28) -> view returns (10000, 1x28x28 = 784)
        y = torch.tensor([ds[i][1] for i in idx]) # return targets in train set with shape of (2000,) which is an array of 2000 target labels-1D
        # (2000,) is 1D while (2000,1) is 2D
        return x, y
    return tr, stack(tr, tr_idx), stack(va, va_idx) 