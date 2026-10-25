# src/train.py
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader


torch.manual_seed(0)
train_ds, ev_train, ev_val = get_mnist()
model = make_mlp()
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
loader = DataLoader(train_ds, batch_size=128, shuffle=True)

for ep in range(20):
    model.train()
    for x, y in loader:
        opt.zero_grad()
        F.cross_entropy(model(x.view(len(x), -1)), y).backward()
        opt.step()
    torch.save(model.state_dict(), f"checkpoints/mlp_seed0_ep{ep:02d}.pt")
    print(ep, eval_loss(model, ev_train), eval_loss(model, ev_val))