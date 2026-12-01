"""Train the character-level transformer with AdamW; checkpoint every N steps.

  python scripts/train_transformer.py --out runs/tfm --steps 3000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landscape import data as dat  # noqa: E402
from landscape import experiment as E  # noqa: E402
from landscape import optim  # noqa: E402
from landscape import params as P  # noqa: E402
from landscape.models import transformer as tfm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--text", default="data/opticks.txt")
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--d-model", type=int, default=64)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--d-ff", type=int, default=256)
ap.add_argument("--block", type=int, default=64)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--ckpt-every", type=int, default=50)
ap.add_argument("--eval-windows", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

tok, tr, va = dat.text_splits(E.ROOT / a.text)
mcfg = tfm.Config(vocab_size=tok.vocab_size, block_size=a.block, n_layer=a.layers, n_head=a.heads,
                  d_model=a.d_model, d_ff=a.d_ff)
cfg = dict(model="transformer", text_path=a.text, val_frac=0.1, eval_windows=a.eval_windows, eval_seed=100,
           model_cfg=mcfg.to_dict(), steps=a.steps, batch=a.batch, lr=a.lr, warmup=a.warmup, wd=a.wd,
           ckpt_every=a.ckpt_every, seed=a.seed)
run = Path(a.out)
E.write_config(run, cfg)
params = tfm.init(mcfg, seed=a.seed)
spec = tfm.spec(params)
opt = optim.AdamW(params, weight_decay=a.wd, spec=spec)
sched = optim.warmup_cosine(a.lr, a.steps, a.warmup)
ev = E.eval_fn(cfg)
log = E.Logger(run, ["step", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm", "batch_loss"])
rng = np.random.default_rng(a.seed + 10_000)
print(f"transformer {mcfg}: {P.num_params(params):,} params; {len(tr):,} train / {len(va):,} val chars")


def checkpoint(step, batch_loss):
    r = ev(params)
    P.save(run / f"ckpt_{step:06d}.npz", params, step=step)
    log.log(step=step, lr=sched(max(step - 1, 0)), weight_norm=E.weight_norm(params, spec),
            batch_loss=batch_loss, **r)
    return r


checkpoint(0, float("nan"))
t0, running = time.time(), []
for step in range(1, a.steps + 1):
    w = dat.sample_windows(tr, a.batch, a.block, rng)
    loss, g = tfm.loss_and_grad(params, w, a.heads)
    if not np.isfinite(loss):  # real divergence (not the spurious macOS matmul warnings)
        sys.exit(f"training diverged at step {step}: loss = {loss}. Lower --lr.")
    opt.step(params, g, sched(step - 1))
    running.append(loss)
    if step % a.ckpt_every == 0:
        r = checkpoint(step, float(np.mean(running)))
        print(f"step {step:5d} lr {sched(step - 1):.5f} batch {np.mean(running):.4f} "
              f"train {r['train_loss']:.4f} val {r['val_loss']:.4f} val_acc {100 * r['val_acc']:.1f}% "
              f"({time.time() - t0:.0f}s)", flush=True)
        running = []
print(tfm.generate(params, tok, "The Rays of Light ", 200, a.heads, a.block, seed=0, temperature=0.8))
