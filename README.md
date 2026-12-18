# SYDE 522: Music Genre Classification

Comparing a perceptron, linear SVM, RBF SVM and kNN on Spotify audio features
(Kaggle Spotify Tracks dataset) for 5 genres: classical, hip-hop, metal, rock, alt-rock.

## Setup

```bash
pip install -r requirements.txt
```

1. Download `dataset.csv` from https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. Put it at `data/raw/dataset.csv` (do not edit it).
3. Run the cleaning script from the repo root:

```bash
python -m scripts.clean_data
```

This writes `data/processed/tracks_clean.csv`, `results/genre_counts.csv` and
`results/cleaning_log.csv` (rows removed at each step, for the paper).

## Rules so our results are comparable

- **Always load data with `load_clean()`** and never re-clean inside an experiment.
- **One fixed test set for everything.** `data/processed/fixed_holdout_split.csv`
  marks 566 tracks (176 artists) as test and 2,261 as development. Sweeps use
  5 repeats x 5 artist-grouped folds of the development tracks only
  (`experiments/common.py: fixed_protocol`, same as `svm_fixed_holdout.py`).
- **One setting per model**, chosen by mean validation macro-F1 over all 25 folds,
  refit on the development set, and scored once on the test set (Exp 1 only).
- **Use `plot_style`** for every figure (same model colours, IEEE-sized fonts).
- Genres, seeds and feature sets live in `src/config.py`. Change them there only.

## Running the experiments

Run from the repo root, in this order (Exp 5 `--model auto` needs all four sweeps):

```bash
python -m experiments.svm_fixed_holdout           # Exp 3 + 4 (see experiments/SVM.md)
python -m experiments.perceptron_sweep            # Exp 2
python -m experiments.knn_sweep                   # kNN sweep
python -m experiments.feature_ablation            # Exp 5 (strongest model, validation only)
python -m experiments.compare_models              # Exp 1 (the only script that uses the test set)
```

Add `--quick` to any of mine for a 2-repeat, small-grid check that the script runs; it
writes to `results/<name>_quick/` (git-ignored) and its numbers are not results.
Grids for every model live in `experiments/models.py`; shared selection, bootstrap
intervals and confusion plots in `experiments/common.py`. Tests:
`pip install -r requirements-dev.txt && python -m pytest`.

## Layout

```
data/raw/            Kaggle CSV (unchanged)
data/processed/      cleaned CSV (generated)
src/config.py        genres, seeds, features
src/data.py          cleaning, preprocessing, artist-grouped splits
src/evaluate.py      cross_validate(), final_test(), summarize()
src/plot_style.py    shared figure style
scripts/clean_data.py
experiments/         one script per experiment (see example_sweep.py)
results/             CSVs of raw per-seed/per-fold scores
figures/             PDFs/PNGs for the paper
```

## Who does what

| Experiment | Owner | Branch |
|---|---|---|
| Data cleaning, splits, plot style | Kean | `main` |
| Exp 1: algorithm comparison (test set) | Kean | `exp1-comparison` |
| Exp 2: perceptron sweep | Kean | `exp2-perceptron` |
| Exp 3: linear SVM sweep | Jarryd | `exp3-linear-svm` |
| Exp 4: RBF SVM sweep | Jarryd | `exp4-rbf-svm` |
| kNN sweep | Kean | `exp-knn` |
| Exp 5: feature ablation | Kean | `exp5-features` |

Work on your own branch and only add new files under `experiments/`, `results/`
and `figures/`. Changes to `src/` go through `main` so we both pick them up.
