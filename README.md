# Neighborhood-Based Hyperspectral Classification of Wetland Plant Species With Limited Field Labels

This package reproduces the target-pixel classification experiments for 181 verified targets and 11 species at Rudong Jueju Wetland. It includes the prepared 224-band spectra, the frozen spatial splits, code to refit seven models, and the held-out predictions used in the paper.

## Recompute the reported results

Run `python reproduce.py` with Python 3.10 or later. The script uses the standard library and writes Tables I–VIII and the Figure 5 values to `results/`. It pools the three outer folds within each partition and seed, computes Macro-F1 over all 11 classes, and averages over seeds before averaging over partitions. Standard deviations across partitions use the sample standard deviation. Figure 5 error bars show seed variability within each partition. Scores are percentages and changes are percentage points computed before rounding.

## Refit the models

Use Python 3.10 in a virtual environment. Install the numerical dependencies and, for the four neural models, the matching PyTorch and torchvision builds. The archived neural runs used PyTorch 2.9.0 with CUDA 12.8 and IEEE float32 on an NVIDIA GeForce RTX 5060 Ti.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python fetch_models.py
python train.py --check-data
python train.py --output runs/published
python reproduce.py --predictions runs/published/predictions.csv --output runs/published-tables
```

The default training command fits all outer folds from scratch using `data/selected.json`. Use `--selection nested` to refit and select hyperparameters on the two inner folds as well. The command writes new predictions, selected settings, and counts of predictions matching the archived results to the specified new directory. Neural predictions can vary across software and hardware builds. CPU fitting uses `--device cpu` and a matching CPU PyTorch build. The classical classifiers require only `requirements.txt`.

To run one model in one outer fold before starting the full suite:

```sh
python train.py --model Shallow --partition P1 --fold 1 --seed 20261102 --output runs/shallow-check
```

For neural models, omit `--seed` to fit all three archived seeds. The table script expects the full prediction set. The DSFormer inner fits use the full training batch and are the most computationally expensive part of nested selection.

`fetch_models.py` retrieves four pinned source and configuration files into `.models/` and checks their Git blob identities. The training command accepts the same `--models-dir` for an offline directory with those files. The upstream repositories describe their terms and citation requirements.

- [SSFTT source](https://github.com/zgr6010/HSI_SSFTT/tree/994f5d72e4cf22e92d9b5ab9743e33dfdf642e1d)
- [HyperRoPE-SST source](https://github.com/zirakkk/hyperrope-sst/tree/4cce03f7bb4871476a691ec9afc774cb9a81ac97)
- [DSFormer source](https://github.com/YichuXu/DSFormer/tree/19d48315c79b3e1cf20672743922fdc6dc1cf63a)

## Data

- `data/spectra.npz` contains a single `float32` array with axes target, row, column, and band and shape `(181, 19, 19, 224)`. Targets follow `targets.csv` and each anchor is at zero-based row and column `(10, 10)`. Bands retain the original order across 399.26–1002.28 nm. All spatial indices are relative to the target. Load the archive with `numpy.load(..., allow_pickle=False)`.
- The two 181-element `uint8` arrays in the spectral archive preserve the random number draw sizes for fixed SSFTT and HyperRoPE-SST minibatch order (`ssftt_fixed_draw_sizes`) and paired DSFormer geometry (`dsformer_geometry_draw_sizes`). The training candidates and fixed center, median and mean spectra are derived from the spectral windows.
- `targets.csv` and `species.csv` link study-specific target identifiers to class codes and names. The same target is reused across partitions. `splits.csv` records training and evaluation membership. Inner fold 0 denotes the outer split. Inner folds 1 and 2 are nested in its training pool. Targets absent from the applicable pool after splitting were excluded by the buffer.
- `search.csv` records the 100 relative offsets per target and the archived 224-band spectral angle in radians. `train.py --check-data` recomputes the spectral angles and checks all candidate decisions. The shared pool contains 8,634 positions with 23–49 positions per target.
- `predictions.csv` contains the archived held-out predictions. The shallow mean baseline is shared between the two experiments. `mean_aug` denotes augmentation for the shallow model, and `fixed` and `shifted` denote the two patch conditions. LR and SVC use a seed placeholder of 0. RF uses seed 20261015. Each neural network uses seeds 20261102, 20261103 and 20261104.
- `parameters.json` and `selected.json` contain the search grids and settings selected for the nine outer folds.
- `maps.npz` contains the archived predictions for the six 200 × 200 example areas in Figures 6 and 7. The fixed and shifted arrays are ordered by site, model, row and column. Values index `class_codes`. The `targets` and `anchor_px` arrays identify the held-out pixels within the examples. These maps illustrate spatial predictions. The training commands evaluate the target pixels and reproduce Tables I–VIII and Figure 5.

## Training protocol

Each fit uses the training membership of its own fold. For the neural models, nested selection pools predictions from the two inner folds separately for each seed, then averages the three Macro-F1 scores. Ties favor fewer updates and then the first learning rate in the grid. The two patch conditions share settings selected on the fixed inputs. The shallow model selects settings separately for each of its four inputs.

The shallow network uses training-fold standardization and class-frequency logit correction. Its augmented condition uses the entire eligible pool of 10 × 10 means, weighting training targets equally. DSFormer uses training-fold min–max scaling and non-whitened 30-component PCA. SSFTT and HyperRoPE-SST use training-fold whitened 30-component PCA. All PCA fits use fixed windows. Each shifted patch model draws one eligible window per training target per update. Both DSFormer conditions use the same flips and rotations for each fold and seed. Every evaluation uses the fixed input at the verified target.
