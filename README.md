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
python -m pip install numpy scipy matplotlib          # nothing else is used
python tests/run_tests.py                             # 13 correctness tests, no pytest needed
python scripts/fetch_mnist.py                         # MNIST into data/mnist/
bash scripts/run_all.sh mnist        # or: digits | transformer | all
```

**macOS note.** On Apple Silicon, NumPy can print `RuntimeWarning: divide by
zero / overflow / invalid value encountered in matmul`. This is a known issue
with Apple's Accelerate library: the warnings are spurious and the results are
correct. `python scripts/check_env.py` confirms it on your machine. Real
divergence cannot pass silently, because the training scripts exit with an
error as soon as the loss becomes NaN or inf.

All models have hand-written backward passes, checked against finite
differences, so no autodiff library is needed. JAX is permitted by the course
but was not used: the development environment had no JAX and no network access.

## Data

| Dataset | Use | Source |
|---|---|---|
| MNIST | MLP (main experiments) | `scripts/fetch_mnist.py`; 55k train / 5k val split from the 60k training set (seed 0); test set untouched |
| UCI optical digits (8×8, 1,797 images) | development stand-in for MNIST | `data/uci_digits.csv.gz` (as bundled with scikit-learn; read with NumPy only) |
| Newton, *Opticks* (Project Gutenberg, public domain) | transformer | `data/opticks.txt`, sha256 `d4a9ac22…bbd`; first 90% of characters train, last 10% validation |

**Fixed evaluation sets.** Every landscape evaluation uses the same fixed
subsets: 5,000 training and 5,000 validation examples for the MLP (seeds 100 and
101), and 128 windows of 64 characters from each split for the transformer.
`landscape/experiment.py` rebuilds them from a run's `config.json`, so analysis
scripts always use the same sets the training run logged.

## Code layout

```
landscape/
  params.py        parameter dicts, flatten/unflatten, checkpoint I/O, ParamSpec (what is a filter?)
  directions.py    random directions; none/global/layer/filter normalization; PCA directions; projection
  surfaces.py      1-D interpolation, 1-D and 2-D slices
  hessian.py       Hessian-vector products (finite differences of gradients), Lanczos eigenvalues
  plotting.py      contours, surfaces, trajectories, 1-D curves (consistent colors and levels)
  experiment.py    run directories, fixed eval sets, eval/grad functions
  models/mlp.py, models/transformer.py   forward + manual backprop + exact symmetries
scripts/           train_*.py, exp_*.py (one per experiment), run_all.sh, fetch_mnist.py
tests/             gradient checks and landscape correctness tests
results/<dataset>/<experiment>/   figures (.png/.pdf) and the cached grids (.npz) behind them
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
  from a central difference of exact float64 gradients.

## Experiments

| ID | Question | Paper counterpart | Script |
|---|---|---|---|
| E1 | What does linear interpolation show (init→final, checkpoint→final, small→large batch)? | Goodfellow et al.; Fig. 2(a, d) | `exp_interpolation.py` |
| E2 | How do train and validation landscapes differ around early, middle and final checkpoints? | Fig. 3 (train only, final only in the paper) | `exp_slices.py` |
| E2b | Same question over 5 independent directions per checkpoint, with mean ± sd and train/val curvature | (statistical version of E2) | `exp_trainval.py` |
| E3 | Does each normalization cancel exact symmetries of the network? How do axis range, contour levels, clipping and 3-D rendering change the picture? | Sec. 4–5; App. A.2, Figs. 11–13 | `exp_normalization.py` |
| E4 | Random vs. trajectory-derived (PCA) directions: what does a trajectory plot show, and how faithful is it? | Sec. 7, Figs. 8–9; random-walk control from Antognini & Sohl-Dickstein (2018) | `exp_trajectory.py` |
| E5 | Small vs. large batch, with and without weight decay: do raw and filter-normalized sharpness agree with generalization? | Fig. 2 vs. Fig. 3 | `exp_sharpness.py` |
| X1 | Optional: interpolation between independently trained models | Goodfellow et al.; Entezari et al. 2022 | `exp_interpolation.py` (seed 0 vs 1) |

## Deviations from the paper (documented for the reproduction)

- **Models and data:** a 2-hidden-layer ReLU MLP (128-128) on MNIST and a
  2-layer pre-LN transformer (d=64, 4 heads, ≈116k parameters) on 0.5 MB of
  text, instead of VGG/ResNet/DenseNet on CIFAR-10. There is no BatchNorm, so
  the exact BN scale invariance that motivates filter normalization does not
  hold. E3 tests which symmetries these networks do have.
- **Evaluation:** fixed subsets (5k examples / 8,192 tokens), not the full
  training set.
- **Grids:** 31×31 (MLP) and 17×17 (transformer), against the paper's 51×51 up
  to 251×251. Grid-argmin offsets of one cell are within resolution.
- **Training budget:** 30 epochs for the MNIST MLP and 3,000 AdamW steps for the
  transformer, all on CPU.

## Status

- [x] Library, models with gradient checks, 13 tests
- [x] Full pipeline run on the UCI-digits stand-in (`results/digits/`)
- [x] Transformer trained, analyses in `results/transformer/`
- [ ] MNIST runs (`bash scripts/run_all.sh mnist`)
- [ ] Extension X1, report, presentation

## Progress report

`report/` holds the progress report in the course template (`main.tex`, `bib.bib`,
`checklist.tex`). Every experimental number in it is a macro written by
`scripts/make_report_assets.py` from the saved results, so the text cannot drift
from the data. Anything not yet computed appears as a red **[pending]** marker.

```bash
bash scripts/run_all.sh progress      # ~3 min: MNIST pieces added after the first run + report assets
cd report && latexmk -pdf main.tex     # or upload the report/ folder to Overleaf
```

Lines marked `% CHECK` in `main.tex` describe MNIST results that were not yet
available when the text was drafted; reread them once the numbers fill in.

## Preliminary findings

1. **Normalization vs. exact symmetries (E3-A).** The table gives the ratio of
   mean directional curvature dᵀHd between functionally identical networks
   (1 = invariant). MLP values are from the digits stand-in until the MNIST
   rerun; the transformer values are final.

   | Symmetry | none | global | layer | filter |
   |---|---|---|---|---|
   | MLP, uniform per-layer neuron rescale | 77 | 667 | **1** | **1** |
   | MLP, per-neuron rescale | 4.8 | 28 | 22 | 4.3 |
   | Transformer, per-dim Q/K rescale | 1.09 | 1.69 | 1.41 | **1** |
   | Transformer, per-dim V/O rescale | 1.39 | 1.59 | 1.70 | 1.27 |

2. **Train vs. validation (E2b, 5 directions).** For the transformer, training
   and validation minima coincide with the checkpoint, and curvature grows 17×
   over training (progressive sharpening). On the digits MLP, once training
   loss is near zero, training curvature collapses, validation curvature stays
   about 5× higher, and the validation minimum is off-centre in 4 of 5
   directions.
3. **Plotting choices (E3-C)** turn one slice into a "wide flat basin", a
   "nested bowl" or a "plateau".
4. **Trajectories (E4).** PCA planes hold 87–96% of the variance, against 76%
   for a random-walk control. More than 90% of the transformer's late-training
   displacement lies outside the plane.
5. **Paper Fig. 2 vs. Fig. 3 (E5).** The raw-direction "flip" did not
   reproduce; the filter-normalized ordering agrees with the paper. Large-batch
   runs end at higher training loss, which confounds the comparison.
6. **Two bugs found by checks, both fixed and covered by tests:**
   - Direction and initialization RNGs shared a stream.
   - Finite-difference curvature with a 1e-4 step is wrong for ReLU networks,
     because units switch on/off inside the step. The step is now 1e-7, and
     old cached results are recomputed automatically.

## Contributions

*(to be completed)*
