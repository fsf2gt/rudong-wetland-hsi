# Neighborhood-Based Hyperspectral Classification of Wetland Plant Species With Limited Field Labels

This package reproduces the numerical results from held-out predictions for 181 verified target pixels at Rudong Jueju Wetland. The reported tables and Figure 5 values are included in `results/`. The original imagery, absolute coordinates, prepared spectral inputs, trained weights and complete end-to-end training workflow are not included in this version.

## Recompute the reported results

Run `python reproduce.py` with Python 3.10 or later. No packages, network access, or GPU are required. The script writes CSVs to `results/`. Files I–V cover sample counts and F1 scores. VI lists search grids, VII gives fold sizes, and VIII reports species precision and recall. The Figure 5 CSV contains the paired changes and seed variability. Scores are percentages and differences are percentage points, computed before rounding.

## Data

- `targets.csv` and `species.csv` link study-specific identifiers to class codes and names. The same target is reused across partitions.
- `splits.csv` records training and evaluation membership. Inner fold 0 denotes the outer split. Inner folds 1 and 2 are nested in its training pool. Targets absent from the applicable pool after splitting were excluded by the buffer.
- `search.csv` records the 100 offsets per target and the archived 224-band spectral angle in radians. The script checks which positions satisfy the joint window constraints and angle threshold. It does not derive angles from spectra.
- `predictions.csv` contains one prediction per target, condition, partition and seed. The shallow mean baseline is shared between the two experiments. For shallow inputs, mean_aug denotes augmentation. For patch models, fixed and shifted denote baseline and augmented training. LR and SVC use a seed placeholder of 0. RF uses a single fixed seed. Each neural network uses three seeds.
- `parameters.json` and `selected.json` contain the search settings and selected hyperparameters for the nine outer folds. Patch models share the baseline settings across both training conditions.
- `maps.npz` contains the six 200 × 200 example areas in Figures 6 and 7. Use NumPy with allow_pickle=False. The shifted and fixed arrays are ordered by site, model, row and column. Values index class_codes. The targets and anchor_px arrays identify the held-out pixels. The maps are illustrations, not an independent map accuracy assessment.

Within a partition and seed, predictions from three outer folds are pooled before scoring. Neural network scores are averaged across seeds first. Between-partition variation is reported as the sample standard deviation over P1–P3.

## Neighborhood method

`neighborhood.py` contains the core neighborhood selection, sample weighting, per-step sampling and patch extraction routines adapted from the experiment implementation. These routines require NumPy and the corresponding spectral inputs; the archived candidate table permits checking the spatial and spectral-angle selection without those inputs.

The external model implementations used in the experiments were:

- [SSFTT](https://github.com/zgr6010/HSI_SSFTT/tree/994f5d72e4cf22e92d9b5ab9743e33dfdf642e1d)
- [HyperRoPE-SST](https://github.com/zirakkk/hyperrope-sst/tree/4cce03f7bb4871476a691ec9afc774cb9a81ac97)
- [DSFormer](https://github.com/YichuXu/DSFormer/tree/19d48315c79b3e1cf20672743922fdc6dc1cf63a)

The source links identify the external architectures, not a complete training pipeline for this dataset.
