# Learning Shared Constraints with Attention

Code accompanying the paper *Learning Shared Constraints with Attention*
(M. Defresne, T. Schiex).

Passive constraint acquisition from solution examples with a neuro-symbolic
architecture: a neural network predicts a **factorized Cost Function Network**,
i.e. a small set of shared cost tables (the "value" tensors) together with the
scopes on which they apply (the "attention" tensors). The whole model is
trained end-to-end with the Emmental pseudo-log-likelihood (E-PLL), a
probabilistic loss with informative gradients, and decoded exactly by a
discrete solver (toulbar2) at inference. The factorized representation breaks
the pairwise (arity-2) restriction of dense neuro-symbolic CFNs, making
higher-arity constraints (ternary, for Parity) learnable, and improves data
efficiency, noise robustness and interpretability.

This repository is a streamlined version of the
[emmental-pll](https://github.com/mdefresne/emmental_pll) code base, kept
minimal for reviewing: it contains exactly the code and experiments of the
paper. Dense pairwise baselines for Futoshiki come from the original
repository.

## Requirements

Python 3.9+ with `torch`, `torchvision`, `pytoulbar2`, `pandas`, `matplotlib`,
`scipy`. With [uv](https://docs.astral.sh/uv/) (recommended), everything is
installed automatically on the first `uv run` command:

```
uv run main.py --help
```

Or with pip:

```
pip3 install torch torchvision pytoulbar2 pandas matplotlib scipy
```

The compute device is autoselected (CUDA, then Apple MPS, then CPU);
override with `--device cpu|mps|cuda|cuda:N` or the `TORCH_DEVICE`
environment variable. All paper experiments run on a single CPU core, except
Visual Sudoku, which additionally uses one GPU.

## Data

```
bash download_data.sh
```

(assumes `wget` and `unzip`). Datasets are downloaded to `Data_raw/`:

| Dataset | Used by | Size |
|---|---|---|
| RRN Sudoku (`sudoku-hard`) | Sudoku (Table 1), Visual Sudoku grids (Table 2) | 14 MB |
| Futoshiki (`futoshiki/futoshi.pkl`) | Futoshiki (Table 2) | 104 MB |
| ViSudo-PC 9x9 (`ViSudo-PC/mnist_9x9`) | incorrect Sudoku grids for `--negatives` / `--noise` (Table 1) | ~3.3 GB extracted (4 GB archive) |
| SATNet Sudoku, One-of-Many Sudoku | not used by the paper's experiments | — |

## Reproducing the experiments

Each `train_*.sh` script lists the exact commands of the paper (seed 0; the
paper reports 10 initializations, so rerun each command with `--seed` 0 to 9).
Results (training/validation/test) are appended to `Results/PLL.txt`.

| Script | Paper | Runs |
|---|---|---|
| `train_sudoku.sh` | Table 1 | dense vs attention: 100 grids, 50 grids, 30 positive + 30 negative grids, then 100 grids with 1/5/10/15 % noise |
| `train_visual_sudoku.sh` | Table 2 | dense vs attention, 1000 grids, 40 epochs |
| `train_futoshiki.sh` | Table 2 | attention, 2 heads of arity 2 |
| `train_parity.sh` | Table 3 | dense ternary CFN (h = 1); add `--device cpu` for the exact numbers of the paper |

For example, a single Sudoku run with attention from 100 training grids:

```
uv run main.py --problem sudoku --train_size 100 --attention 1 --seed 0
```

## Main options

* `--problem` : `sudoku`, `visual_sudoku`, `futoshiki`, `parity`
* `--attention 1` : factorized (attention) CFN instead of dense
* `--train_size` : number of training grids / words
* `--negatives 1.0` : train with incorrectly labelled grids (bounded loss
  `-log(1 - EPLL)`), as in the 30+30 Sudoku experiment
* `--noise p` : fraction of incorrect grids silently mislabelled as correct
* `--k` : number of cost functions masked per variable by the E-PLL (or a
  fraction in (0, 1); default 10, 0.1 for parity)
* `--seed`, `--epoch_max`, `--lr`, `--path_to_data`, `--filename`

Parity data are synthetic (no download).
