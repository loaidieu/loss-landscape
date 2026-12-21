"""Train the character-level transformer with AdamW, saving a checkpoint every N steps.

Writes runs/<name>/ with config.json, log.csv and ckpt_XXXXXX.npz (XXXXXX = step,
000000 = the initialization). Takes about 2.5 minutes on a laptop CPU.

    python3 -m scripts.train.transformer --out runs/tfm_L2_d64 --steps 3000
"""
import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from landscape import data, optim, runs, tasks
from landscape import params as P
from landscape.models import transformer as tfm
from landscape.paths import PROJECT_ROOT

LOG_FIELDS = ["step", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm", "batch_loss"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="run folder, e.g. runs/tfm_L2_d64")
    parser.add_argument("--text", default="data/opticks.txt")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--block", type=int, default=64, help="context length")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--ckpt-every", type=int, default=50)
    parser.add_argument("--eval-windows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def make_config(args, vocab_size):
    model_cfg = tfm.Config(vocab_size=vocab_size, block_size=args.block, n_layer=args.layers,
                           n_head=args.heads, d_model=args.d_model, d_ff=args.d_ff)
    cfg = dict(model="transformer", text_path=args.text, val_frac=0.1, eval_windows=args.eval_windows,
               eval_seed=100, model_cfg=asdict(model_cfg), steps=args.steps, batch=args.batch, lr=args.lr,
               warmup=args.warmup, wd=args.wd, ckpt_every=args.ckpt_every, seed=args.seed)
    return cfg, model_cfg


def train(cfg, model_cfg, run_dir, train_ids, tok):
    params = tfm.init(model_cfg, seed=cfg["seed"])
    print(f"transformer {model_cfg}: {P.num_params(params):,} params")
    spec = tfm.spec(params)
    opt = optim.AdamW(params, weight_decay=cfg["wd"], spec=spec)
    lr_at = optim.warmup_cosine(cfg["lr"], cfg["steps"], cfg["warmup"])
    evaluate = tasks.eval_fn(cfg)
    log = runs.Logger(run_dir, LOG_FIELDS)
    rng = np.random.default_rng(cfg["seed"] + 10_000)  # picks the windows of each batch
    n_head, block = model_cfg.n_head, model_cfg.block_size

    def save_checkpoint(step, batch_loss):
        r = evaluate(params)
        runs.save_checkpoint(run_dir, step, params, step=step)
        log.log(step=step, lr=lr_at(max(step - 1, 0)), weight_norm=P.weight_norm(params, spec),
                batch_loss=batch_loss, **r)
        return r

    save_checkpoint(0, float("nan"))
    t0 = time.time()
    recent = []  # batch losses since the last checkpoint
    for step in range(1, cfg["steps"] + 1):
        windows = data.sample_windows(train_ids, cfg["batch"], block, rng)
        loss, grads = tfm.loss_and_grad(params, windows, n_head)
        if not np.isfinite(loss):
            sys.exit(f"training diverged at step {step}: loss = {loss}. Lower --lr.")
        opt.step(params, grads, lr_at(step - 1))
        recent.append(loss)
        if step % cfg["ckpt_every"] == 0:
            r = save_checkpoint(step, float(np.mean(recent)))
            print(f"step {step:5d} lr {lr_at(step - 1):.5f} batch {np.mean(recent):.4f} "
                  f"train {r['train_loss']:.4f} val {r['val_loss']:.4f} val_acc {100 * r['val_acc']:.1f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
            recent = []
    print(tfm.generate(params, tok, "The Rays of Light ", 200, n_head, block, seed=0, temperature=0.8))


def main():
    args = parse_args()
    tok, train_ids, val_ids = data.text_splits(PROJECT_ROOT / args.text)
    print(f"{len(train_ids):,} train / {len(val_ids):,} val characters, vocabulary {tok.vocab_size}")
    cfg, model_cfg = make_config(args, tok.vocab_size)
    run_dir = Path(args.out)
    runs.write_config(run_dir, cfg)
    train(cfg, model_cfg, run_dir, train_ids, tok)


if __name__ == "__main__":
    main()
