"""Train the MLP with SGD + momentum and save a checkpoint after every epoch.

Example (paper-style small-batch run with weight decay):
  python scripts/train_mlp.py --data mnist --out runs/mlp_bs128_wd5e-4 --batch 128 --wd 5e-4
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landscape import experiment as E  # noqa: E402
from landscape import optim  # noqa: E402
from landscape import params as P  # noqa: E402
from landscape.models import mlp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="mnist", choices=["mnist", "digits"])
ap.add_argument("--out", required=True)
ap.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--momentum", type=float, default=0.9)
ap.add_argument("--wd", type=float, default=0.0)
ap.add_argument("--milestones", type=int, nargs="*", default=[15, 25])
ap.add_argument("--seed", type=int, default=0, help="init + data-order seed")
ap.add_argument("--n-val", type=int, default=None, help="default 5000 (mnist) / 500 (digits)")
ap.add_argument("--eval-size", type=int, default=5000)
ap.add_argument("--iters-per-ckpt", type=int, default=0,
                help="also save checkpoints every N iterations (0 = per epoch only)")
a = ap.parse_args()

n_val = a.n_val or (5000 if a.data == "mnist" else 500)
cfg = dict(model="mlp", data=a.data, n_val=n_val, split_seed=0, eval_size=a.eval_size, eval_seed=100,
           hidden=a.hidden, epochs=a.epochs, batch=a.batch, lr=a.lr, momentum=a.momentum, wd=a.wd,
           milestones=a.milestones, seed=a.seed, iters_per_ckpt=a.iters_per_ckpt)
run = Path(a.out)
E.write_config(run, cfg)
t = E.task(cfg)
Xtr, ytr = t["train"]
sizes = (Xtr.shape[1], *a.hidden, 10)
params = mlp.init(sizes, seed=a.seed)
spec = mlp.spec(params)
opt = optim.SGD(params, momentum=a.momentum, weight_decay=a.wd)
sched = optim.step_schedule(a.lr, a.milestones)
ev = E.eval_fn(cfg)
log = E.Logger(run, ["epoch", "iter", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm"])
rng = np.random.default_rng(a.seed + 10_000)
print(f"MLP {sizes}: {P.num_params(params):,} params, {len(Xtr)} train examples")


def checkpoint(idx, epoch, it, lr):
    r = ev(params)
    P.save(run / f"ckpt_{idx:06d}.npz", params, epoch=epoch, iter=it)
    log.log(epoch=epoch, iter=it, lr=lr, weight_norm=E.weight_norm(params, spec), **r)
    return r


it, t0 = 0, time.time()
ipe = int(np.ceil(len(Xtr) / a.batch))
scale = a.iters_per_ckpt if a.iters_per_ckpt else ipe  # checkpoint index unit = iterations
checkpoint(0, 0, 0, sched(0))
for ep in range(a.epochs):
    lr = sched(ep)
    perm = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr), a.batch):
        b = perm[i:i + a.batch]
        loss, g = mlp.loss_and_grad(params, Xtr[b], ytr[b])
        if not np.isfinite(loss):  # real divergence (not the spurious macOS matmul warnings)
            sys.exit(f"training diverged at epoch {ep + 1}, iteration {it}: loss = {loss}. Lower --lr.")
        opt.step(params, g, lr)
        it += 1
        if a.iters_per_ckpt and it % a.iters_per_ckpt == 0 and it % ipe != 0:
            checkpoint(it // a.iters_per_ckpt, ep + i / len(Xtr), it, lr)
    r = checkpoint(it // scale, ep + 1, it, lr)
    print(f"epoch {ep + 1:3d} lr {lr:.4f} train {r['train_loss']:.4f}/{100 * r['train_acc']:.2f}% "
          f"val {r['val_loss']:.4f}/{100 * r['val_acc']:.2f}%  |w| {E.weight_norm(params, spec):.2f} "
          f"({time.time() - t0:.0f}s)", flush=True)
