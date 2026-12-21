"""Train the MLP with SGD + momentum and save checkpoints along the way.

Writes runs/<name>/ with config.json, log.csv and ckpt_XXXXXX.npz (XXXXXX = epoch,
000000 = the initialization). Stops if the loss becomes NaN or inf.

Our main run (batch 64 with weight decay):
    python3 -m scripts.train.mlp --data mnist --out runs/mnist_mlp_sb_wd --batch 64 --wd 5e-4
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from landscape import optim, runs, tasks
from landscape import params as P
from landscape.models import mlp

LOG_FIELDS = ["epoch", "iter", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="mnist", choices=["mnist", "digits"])
    parser.add_argument("--out", required=True, help="run folder, e.g. runs/mnist_mlp_sb_wd")
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--wd", type=float, default=0.0, help="weight decay (L2 added to the gradient)")
    parser.add_argument("--milestones", type=int, nargs="*", default=[15, 25], help="epochs where lr drops 10x")
    parser.add_argument("--seed", type=int, default=0, help="seed for the init and the data order")
    parser.add_argument("--n-val", type=int, default=None, help="default: 5000 for mnist, 500 for digits")
    parser.add_argument("--eval-size", type=int, default=5000)
    parser.add_argument("--iters-per-ckpt", type=int, default=0,
                        help="also save a checkpoint every N iterations (0 = only once per epoch)")
    parser.add_argument("--ckpt-every-epochs", type=int, default=1,
                        help="save a checkpoint every N epochs (the last epoch is always saved); "
                             "we use N > 1 for the long large-batch runs so the folders stay small")
    args = parser.parse_args()
    if args.iters_per_ckpt and args.ckpt_every_epochs > 1:
        parser.error("use either --iters-per-ckpt or --ckpt-every-epochs, not both")
    return args


def make_config(args):
    n_val = args.n_val or (5000 if args.data == "mnist" else 500)
    return dict(model="mlp", data=args.data, n_val=n_val, split_seed=0, eval_size=args.eval_size, eval_seed=100,
                hidden=args.hidden, epochs=args.epochs, batch=args.batch, lr=args.lr, momentum=args.momentum,
                wd=args.wd, milestones=args.milestones, seed=args.seed, iters_per_ckpt=args.iters_per_ckpt,
                ckpt_every_epochs=args.ckpt_every_epochs)


def train(cfg, run_dir):
    X, y = tasks.load_data(cfg)["train"]
    sizes = (X.shape[1], *cfg["hidden"], 10)
    params = mlp.init(sizes, seed=cfg["seed"])
    spec = mlp.spec(params)
    opt = optim.SGD(params, momentum=cfg["momentum"], weight_decay=cfg["wd"])
    lr_at = optim.step_schedule(cfg["lr"], cfg["milestones"])
    evaluate = tasks.eval_fn(cfg)
    log = runs.Logger(run_dir, LOG_FIELDS)
    rng = np.random.default_rng(cfg["seed"] + 10_000)  # for the data order
    print(f"MLP {sizes}: {P.num_params(params):,} params, {len(X)} train examples")

    def save_checkpoint(index, epoch, it, lr):
        r = evaluate(params)
        runs.save_checkpoint(run_dir, index, params, epoch=epoch, iter=it)
        log.log(epoch=epoch, iter=it, lr=lr, weight_norm=P.weight_norm(params, spec), **r)
        return r

    batch = cfg["batch"]
    iters_per_epoch = int(np.ceil(len(X) / batch))
    every_iters = cfg["iters_per_ckpt"]
    every_epochs = cfg["ckpt_every_epochs"]
    # the checkpoint index is the epoch, or the iteration / every_iters with --iters-per-ckpt
    index_unit = every_iters if every_iters else iters_per_epoch

    it = 0
    t0 = time.time()
    save_checkpoint(0, 0, 0, lr_at(0))
    for ep in range(cfg["epochs"]):
        lr = lr_at(ep)
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            b = order[i:i + batch]
            loss, grads = mlp.loss_and_grad(params, X[b], y[b])
            # NaN/inf means it really diverged (the macOS matmul warnings are harmless)
            if not np.isfinite(loss):
                sys.exit(f"training diverged at epoch {ep + 1}, iteration {it}: loss = {loss}. Lower --lr.")
            opt.step(params, grads, lr)
            it += 1
            if every_iters and it % every_iters == 0 and it % iters_per_epoch != 0:
                save_checkpoint(it // every_iters, ep + i / len(X), it, lr)

        last_epoch = ep + 1 == cfg["epochs"]
        if (ep + 1) % every_epochs != 0 and not last_epoch:
            continue
        r = save_checkpoint(it // index_unit, ep + 1, it, lr)
        print(f"epoch {ep + 1:3d} lr {lr:.4f} "
              f"train {r['train_loss']:.4f}/{100 * r['train_acc']:.2f}% "
              f"val {r['val_loss']:.4f}/{100 * r['val_acc']:.2f}%  "
              f"|w| {P.weight_norm(params, spec):.2f} ({time.time() - t0:.0f}s)", flush=True)


def main():
    args = parse_args()
    cfg = make_config(args)
    run_dir = Path(args.out)
    runs.write_config(run_dir, cfg)
    train(cfg, run_dir)


if __name__ == "__main__":
    main()
