# Visualizing loss landscapes

Course project for COMP 6701 (Foundations for AI). We reproduce the plotting methods of
[Li et al. (2018), *Visualizing the Loss Landscape of Neural Nets*](https://arxiv.org/abs/1712.09913)
on two small models: an MLP trained on MNIST and a 2-layer transformer that predicts the next
character of Newton's *Opticks*.

We wanted to understand how these plots are made and how much they really tell us about a
network. A 2-D plot only shows one slice through a space with more than 100,000 dimensions, so
none of the figures here should be read as "the" loss landscape.

![One slice of the MLP's training loss drawn six ways](results/mnist/E3_normalization/partC_plotting_scale.png)

*The same slice of the MLP's training loss, drawn six ways.*

## Running it

You need Python 3 with NumPy, SciPy and Matplotlib. Run everything from the project root.

```bash
pip install numpy scipy matplotlib
python3 tests/run_tests.py              # gradient checks and other tests
python3 -m scripts.train.fetch_mnist    # download MNIST
```

Train the MLP (a few seconds) and plot the loss around some of its checkpoints:

```bash
python3 -m scripts.train.mlp --out runs/mnist_mlp_sb_wd --batch 64 --wd 5e-4
python3 -m scripts.experiments.slices --run runs/mnist_mlp_sb_wd --ckpts 1 5 15 30 --tag mnist/my_slices
```

To rerun a whole set of experiments, use `bash scripts/run_all.sh digits` (quick test on a tiny
dataset), `mnist`, `transformer` or `all`. Running everything takes roughly two hours on a laptop
CPU. Every script has a `--help`.

On a Mac you may see `RuntimeWarning: ... encountered in matmul`. This is a known NumPy issue on
Apple Silicon and the results are still correct.

## What is where

| Folder | Content |
|---|---|
| `landscape/` | the main code: models, directions and normalization, slices, curvature, plotting |
| `scripts/train/` | training scripts |
| `scripts/experiments/` | one script per experiment |
| `scripts/report/` | figures and tables for the reports |
| `results/` | saved numbers and figures of every experiment |
| `progress_report/`, `report/` | LaTeX of the progress report and an earlier draft |
| `src/`, `checkpoints/` | our first version of the MLP experiments, in PyTorch |
| `tests/` | tests |

The main code only uses NumPy, so backpropagation is written by hand and checked against finite
differences. Trained models are saved in `runs/`, which is not in the repo.

## Experiments

| Script | What it looks at |
|---|---|
| `interpolation` | loss on the straight line between two networks |
| `slices`, `train_vs_val` | training vs. validation loss around checkpoints |
| `symmetries`, `normalizations` | what each way of normalizing the directions does |
| `plot_settings` | how contour levels and axis range change the picture |
| `trajectory` | the training path on random and PCA planes |
| `sharpness`, `batch_budget` | small vs. large batch training |
| `hessian_spectrum` | largest Hessian eigenvalue vs. random directions |
| `weight_scale` | what happens when the final weights are scaled up |
| `seed_alignment` | (extension) matching the neurons of separately trained networks |

## What we found

Numbers are averages over 3 training seeds. All of them are in `results/seeds/summary.txt`.

- How a plot is drawn matters a lot. The same slice can look like a wide flat basin or a narrow
  bowl, depending on the contour levels.
- Filter normalization removes the effect of rescaling a whole layer, but not of rescaling every
  neuron by its own factor.
- The validation minimum of the MLP is slightly off from the trained weights. For the transformer
  both minima are at the trained weights.
- A PCA plane of the training path explains about 80% of the variance for the MLP, but a random
  walk already gets 76%. More than 90% of the movement late in training is outside the plane.
- Large batch training gives sharper minima, as in the paper. The gap is about 20 times after the
  same number of epochs, but only 3 to 4 times at the same training loss.
- The sharpest direction is thousands of times more curved than a random one, so random slices
  miss it.
- There is a big loss barrier between two MLPs trained from different seeds. It almost disappears
  after matching up their neurons.

## Limitations

Our models are small, and we did not repeat the paper's experiments on ResNets and CIFAR-10. We
used 3 seeds and only a few random directions per model.

## Contributions

- **Tat Loai Dieu Lieu**: first version of the project in PyTorch (`src/`). MNIST loading, the MLP
  and its training with a checkpoint per epoch, random directions with layer and filter
  normalization, 2-D slices, and the first interpolation, contour and 3-D plots.
- **Burhan Reshi**: NumPy version (`landscape/`, `scripts/`). The transformer, PCA trajectories,
  curvature and Hessian measurements, the batch size and seed experiments, tests, and the final
  results and figures.
