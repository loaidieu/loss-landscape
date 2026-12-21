# Visualizing loss surfaces of neural networks

A NumPy-only re-implementation and study of the methods in Li et al.,
*Visualizing the Loss Landscape of Neural Nets* (NeurIPS 2018): 1-D interpolation,
2-D slices with normalized random directions, and projections of training
trajectories. The models are an MLP on MNIST and a 2-layer character-level
transformer on a fixed public-domain text.

**Guiding question.** *How much of what a loss-landscape plot shows is a property
of the network, and how much is produced by how the plot was made?* The choices
in question are the directions, their normalization, the slice center, the
train or validation split, the axis range and the contour levels.

> A 2-D slice shows the loss on one plane through a ~10⁵-dimensional space. It
> is not the loss landscape, and nothing here should be read as if it were.

## Setup

```bash
python3 -m pip install numpy scipy matplotlib       # nothing else is used
python3 tests/run_tests.py                          # 15 correctness tests, no pytest needed
python3 -m scripts.train.fetch_mnist                # MNIST into data/mnist/
bash scripts/run_all.sh mnist                       # or: digits | transformer | final | report | all
DRY_RUN=1 bash scripts/run_all.sh mnist             # only print what a stage would run
```

Every script runs **from the project root as a module** (`python3 -m scripts.<folder>.<name>`),
and every script explains itself with `--help`. For example, one experiment on its own:

```bash
python3 -m scripts.experiments.slices --run runs/mnist_mlp_sb_wd --ckpts 1 5 15 30 --tag mnist/E2_slices
```

`run_all.sh` calls `python3`; make sure it has NumPy, SciPy and Matplotlib (activate your
virtual environment first, or run `PYTHON=/path/to/python bash scripts/run_all.sh ...`).

**macOS note.** On Apple Silicon, NumPy can print `RuntimeWarning: divide by
zero / overflow / invalid value encountered in matmul`. This is a known issue
with Apple's Accelerate library: the warnings are spurious and the results are
correct. `python3 -m scripts.tools.check_env` confirms it on your machine. Real
divergence cannot pass silently, because the training scripts exit with an
error as soon as the loss becomes NaN or inf.

All models have hand-written backward passes, checked against finite
differences, so no autodiff library is needed. JAX is permitted by the course
but was not used: the development environment had no JAX and no network access.

## Data

| Dataset | Use | Source |
|---|---|---|
| MNIST | MLP (main experiments) | `python3 -m scripts.train.fetch_mnist`; 55k train / 5k val split from the 60k training set (seed 0); test set untouched |
| UCI optical digits (8×8, 1,797 images) | development stand-in for MNIST | `data/uci_digits.csv.gz` (as bundled with scikit-learn; read with NumPy only) |
| Newton, *Opticks* (Project Gutenberg, public domain) | transformer | `data/opticks.txt`, sha256 `d4a9ac22…bbd`; first 90% of characters train, last 10% validation |

**Fixed evaluation sets.** Every landscape evaluation uses the same fixed
subsets: 5,000 training and 5,000 validation examples for the MLP (seeds 100 and
101), and 128 windows of 64 characters from each split for the transformer.
`landscape/tasks.py` rebuilds them from a run's `config.json`, so analysis
scripts always use the same sets the training run logged.

## Code layout

```
landscape/                  the library (importable, no command-line code)
  directions.py             random directions, their normalization (none/global/layer/filter),
                            PCA directions from a training path, projection onto a plane
  surfaces.py               1-D interpolation, 1-D and 2-D slices of the loss
  hessian.py                Hessian-vector products, curvature d^T H d, extreme eigenvalues (Lanczos)
  sharpness.py              one-call sharpness summary of a checkpoint
  alignment.py              permutation alignment of two MLPs (weight matching)
  models/mlp.py             ReLU MLP with hand-written backprop and its exact symmetries
  models/transformer.py     small pre-LayerNorm transformer (model, loss, symmetries)
  models/transformer_layers.py   layer norm, causal attention, GELU MLP: forward + backward
  data.py                   MNIST, UCI digits, character-level text, fixed evaluation sets
  optim.py                  SGD with momentum, AdamW, learning-rate schedules
  params.py                 parameter dicts, the "spec" (which axis is a filter?), vector math on them
  runs.py                   run folders: config.json, log.csv, ckpt_*.npz
  tasks.py                  data / eval / gradient functions rebuilt from a run's config
  results.py                result files (.npz) in results/<tag>/
  plotting.py               contour, surface, trajectory and 1-D figures in one style
  paths.py                  project folders (data/, runs/, results/)

scripts/                    everything you run (python3 -m scripts.<folder>.<name>)
  train/                    fetch_mnist, mlp, transformer
  experiments/              one file per experiment (see the table below)
  report/                   summarize_seeds, report_assets (+ assets/), progress_figures
  tools/check_env.py        are the macOS matmul warnings real? (they are not)
  run_all.sh                runs a whole stage; the stages are in scripts/stages/*.sh
  common.py                 'run@checkpoint' references, checkpoint labels

tests/                      gradient checks and correctness tests (python3 tests/run_tests.py)
runs/<name>/                training runs (not in git; run_all.sh recreates them)
results/<model>/<experiment>/   numbers (.npz) and figures (.png/.pdf) of every experiment
results/seeds/summary.txt   every headline number as mean ± s.d. over 3 seeds
report/, progress_report/   LaTeX: the earlier report draft and the submitted progress report
```

## Design decisions (and why)

- **What a filter is.** Dense layers compute `x @ W` with `W` of shape
  (fan_in, fan_out), so a filter is a column (`filter_axis = 1`). Embedding
  tables use rows (`filter_axis = 0`), which matches the reference
  implementation's convention for `nn.Embedding`. A unit test checks that every
  normalized filter has the norm of its weight filter.
- **1-D parameters** (biases, LayerNorm gains and biases) are not perturbed by
  default (`one_d="zero"`), matching the reference code's `ignore='biasbn'`.
  `one_d="include"` is available.
- **Normalizations compared:** `none` (raw N(0,1)), `global` (‖d‖ = ‖θ‖),
  `layer` (per tensor) and `filter` (per filter, as in the paper).
- **Direction seeds.** Directions come from a separate RNG stream
  (`default_rng([271828, seed])`). With a shared stream, seed 0's "random"
  direction was exactly the model's initialization. This was found by a sanity
  check and is now a regression test.
- **PCA directions** follow the reference code: rows θᵢ − θ_final,
  mean-centered, 1-D parameters masked. Directions are orthonormal, so axes are
  in units of parameter distance. Projection uses least squares, so
  non-orthogonal directions also work.
- **Apparent sharpness** is measured scale-free as the directional curvature
  dᵀHd at the center: the second derivative of the 1-D slice. It is computed
  from a central difference of exact float64 gradients. The relative step starts
  at 1e-7 and is divided by 10 until two consecutive steps agree, so a ReLU
  switching on or off inside the step cannot corrupt it (`landscape/hessian.py`).
- **Large-batch budget.** At equal epochs, batch 4096 takes 64× fewer steps than
  batch 64 and stops at a much higher training loss. The E5 comparison therefore
  uses batch-4096 runs retrained for longer, with the same schedule shape, until
  their training loss matches the batch-64 run's: 960 epochs with weight decay,
  384 without (`scripts/stages/mnist_batch_budget.sh`).

## Experiments

| ID | Question | Paper counterpart | Script (in `scripts/`) |
|---|---|---|---|
| E1 | What does linear interpolation show (init→final, checkpoint→final, small→large batch)? | Goodfellow et al.; Fig. 2(a, d) | `experiments/interpolation.py` |
| E2 | How do train and validation landscapes differ around early, middle and final checkpoints? | Fig. 3 (train only, final only in the paper) | `experiments/slices.py` |
| E2b | Same question over 5 independent directions per checkpoint, with mean ± sd and train/val curvature | (statistical version of E2) | `experiments/train_vs_val.py` |
| E3 | Does each normalization cancel exact symmetries of the network? How do axis range, contour levels, clipping and 3-D rendering change the picture? | Sec. 4–5; App. A.2, Figs. 11–13 | `experiments/symmetries.py`, `normalizations.py`, `plot_settings.py` |
| E4 | Random vs. trajectory-derived (PCA) directions: what does a trajectory plot show, and how faithful is it? | Sec. 7, Figs. 8–9; random-walk control from Antognini & Sohl-Dickstein (2018) | `experiments/trajectory.py` |
| E5 | Small vs. large batch, with and without weight decay, at equal epochs and at matched training loss: do raw and filter-normalized sharpness agree with generalization? | Fig. 2 vs. Fig. 3 | `experiments/sharpness.py` |
| E5b | How does the large-batch training budget (30–960 epochs) change that comparison? | (control for E5) | `experiments/batch_budget.py` |
| E1b | Why does training loss keep falling past the final checkpoint on the init→final line? (loss of c·θ for a range of scales c) | — | `experiments/weight_scale.py` |
| E6 | Do random directions see the sharp directions? Largest / smallest Hessian eigenvalues (Lanczos) vs. the curvature of random directions | Li et al. Fig. 7; Sagun et al. 2017 | `experiments/hessian_spectrum.py` |
| X1 | Optional: interpolation between independently trained models | Goodfellow et al.; Entezari et al. 2022 | `experiments/interpolation.py` (seed 0 vs 1) |
| X2 | Optional: does permutation alignment (weight matching) remove the barrier between seeds? | Entezari et al. 2022; Ainsworth et al. 2023 | `experiments/seed_alignment.py`, `landscape/alignment.py` |
| — | Every headline number as mean ± s.d. over 3 training seeds | — | `report/summarize_seeds.py` → `results/seeds/` |

## Deviations from the paper (documented for the reproduction)

- **Models and data:** a 2-hidden-layer ReLU MLP (128-128) on MNIST and a
  2-layer pre-LN transformer (d=64, 4 heads, ≈116k parameters) on 0.5 MB of
  text, instead of VGG/ResNet/DenseNet on CIFAR-10. There is no BatchNorm, so
  the exact BN scale invariance that motivates filter normalization does not
  hold. E3 tests which symmetries these networks do have.
- **Evaluation:** fixed subsets (5k examples / 8,192 tokens), not the full
  training set.
- **Grids:** 31×31 for both models, against the paper's 51×51 up to 251×251.
  Grid-argmin offsets of one cell are within resolution.
- **Training budget:** 30 epochs for the MNIST MLP and 3,000 AdamW steps for the
  transformer, all on CPU.

## Status

- [x] Library, models with gradient checks, 15 tests
- [x] Full pipeline run on the UCI-digits stand-in (`results/digits/`)
- [x] Transformer trained (3 seeds), analyses on 31×31 grids in `results/transformer/`
      (checkpoints are not kept in the repository: `run_all.sh transformer`
      retrains them in a few minutes)
- [x] MNIST runs and analyses (`results/mnist/`), progress report (`progress_report/`)
- [x] Large-batch runs at matched training loss (E5, E5b)
- [x] 3 training seeds for every headline number (`results/seeds/summary.txt`)
- [x] Hessian eigenvalues (E6), weight-scale check (E1b)
- [x] Extensions X1 (barrier between seeds) and X2 (permutation alignment)
- [ ] Final report, presentation

## Reports

- `progress_report/` is the submitted progress report (course template). Its figures come
  from `python3 -m scripts.report.progress_figures`; it is a snapshot, so only the
  `progress` stage redraws them.
- `report/` is the earlier, longer draft. Every experimental number in it is a LaTeX
  macro written by `python3 -m scripts.report.report_assets` from the saved results, so
  the text cannot drift from the data; anything missing shows as a red **[pending]**.

```bash
bash scripts/run_all.sh report        # seed summary + report/figures + report/generated
cd report && latexmk -pdf main.tex     # or upload the folder to Overleaf
```

## Findings

Numbers are mean ± s.d. over 3 training seeds (`results/seeds/summary.txt`), unless a
single seed is named.

1. **Normalization vs. exact symmetries (E3-A).** Ratio of mean directional
   curvature dᵀHd between functionally identical networks (1 = invariant).

   | Symmetry | none | global | layer | filter |
   |---|---|---|---|---|
   | MLP, uniform per-layer neuron rescale | 60 ± 3 | 699 ± 30 | **1** | **1** |
   | MLP, per-neuron rescale | 4.5 ± 0.1 | 20 ± 1 | 29 ± 0.3 | 6.1 ± 0.4 |
   | Transformer, per-dim Q/K rescale | 1.08 ± 0.03 | 1.66 ± 0.06 | 1.38 ± 0.09 | **1** |
   | Transformer, per-dim V/O rescale | 1.39 ± 0.02 | 1.57 ± 0.03 | 1.68 ± 0.05 | 1.29 ± 0.05 |

2. **Train vs. validation (E2b, 5 directions).** Transformer: training and
   validation minima sit at the checkpoint in every direction and seed, and
   curvature grows 19 ± 2× from step 250 to 3,000 (progressive sharpening). MNIST
   MLP at the final checkpoint: the validation minimum is off-centre in 4.3 ± 1.2
   of 5 directions, and validation curvature is 2.5 ± 0.2× training curvature.
3. **Plotting choices (E3-C)** turn one slice into a "wide flat basin", a
   "nested bowl" or a "plateau".
4. **Trajectories (E4).** The top-2 PCA plane holds 79.8% (MLP) and 87.1%
   (transformer) of the variance, against 76% for a random walk with the same
   number of steps. 92% (MLP) and 93% (transformer) of the late-training
   displacement lies outside the plane. For the MLP the contour value under the
   projected path underestimates the checkpoints' true loss by 3.5 ± 0.7× in the
   first half of training; for the transformer the two agree (ratio 0.95).
5. **Paper Fig. 2 vs. Fig. 3 (E5, E5b).** At equal epochs (30), batch 4096 stops
   at 13–69× higher training loss, and its curvature keeps falling as it trains
   longer. At matched training loss the filter-normalized curvature gap shrinks
   from 22 ± 3× to 3.3 ± 0.2× (weight decay) and from 20 ± 3× to 4.3 ± 0.6×
   (none), but large batches remain sharper and less accurate, as in the paper's
   Fig. 3. The raw-direction "flip" does not appear in any seed. The weight-norm
   ordering behind the paper's explanation holds at equal epochs but reverses at
   matched loss (11.8 vs. 15.4). The matched budgets were chosen on seed 0; for
   seed 2 without weight decay the large-batch training loss ends 38% higher.
6. **Random directions vs. the Hessian (E6).** The largest Hessian eigenvalue is
   4,000–11,000× (MLP) and 9,000–23,000× (transformer) the curvature of a random
   direction, so random-direction slices show almost none of the sharpest
   directions. The transformer's largest eigenvalue grows from 141 ± 23 (step
   250) to 651 ± 91 (step 3,000). Negative eigenvalues are small: at the final
   checkpoints at most 7% of the largest (MLP) and under 1% (transformer).
7. **Past the final checkpoint (E1, E1b).** On the init→final line, MLP training
   loss keeps falling after α = 1, with and without weight decay. Scaling the final
   weights does the same (e.g. ×1.35: training loss 4× lower with weight decay)
   while validation loss rises: once the training set is fitted, larger weights
   only make predictions more confident. The checkpoint is not a minimum along
   the scale direction.
8. **Extension: barriers between seeds (X1, X2).** Between independently trained
   MLPs, the training-loss barrier is 0.97 ± 0.10 (weight decay) and 1.31 ± 0.16
   (none), with validation accuracy dropping by 18 and 48 points. After weight
   matching it falls to 0.019 ± 0.001 and 0.047 ± 0.008 (accuracy drop < 1
   point), as reported by Entezari et al. (2022) and Ainsworth et al. (2023).
9. **Three bugs found by checks, all fixed and covered by tests:**
   - Direction and initialization RNGs shared a stream.
   - Finite-difference curvature with a 1e-4 step is wrong for ReLU networks,
     because units switch on/off inside the step.
   - No fixed step is safe for every model: even 1e-7 caught switches for the
     long large-batch runs (dᵀHd ≈ 2,300 instead of 24) and for the ×4-rescaled
     network in E3-A (ratios 272 and 3,150 instead of 60.5 and 699). The step
     is now adaptive, and old cached MLP results are recomputed automatically.

## Contributions

*(to be completed)*
