# Experiments 3 and 4

Run from the repository root with Python 3.11 or newer. To set up the virtual environment with the verified Python version:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

```sh
# Primary sweeps and held-out evaluation
.venv/bin/python -m experiments.svm_sweep --kernel both

# Wider grids for development-fold sensitivity analysis
.venv/bin/python -m experiments.svm_sweep --wide --kernel both
```

Use `--kernel linear` for Experiment 3 or `--kernel rbf` for Experiment 4. The runner uses the repository's `data/processed/tracks_clean.csv`, shared audio features, and artist-grouped splits. The primary run selects settings by validation macro-F1 in each seed and evaluates on its matching test set. The wider sweep stops after cross-validation.

An alternate CSV can be passed with `--csv PATH`. Pass `--csv PATH --synthetic` for a fixture to label and isolate its outputs.

| Output | Location |
| --- | --- |
| Cross-validation scores and held-out reports | `results/svm/` |
| Wider sensitivity scores | `results/svm/wide_cv/` |
| Linear model-selection curve | `figures/svm/exp3_linear/parameter_sweep.pdf` |
| RBF model-selection heatmap | `figures/svm/exp4_rbf/parameter_sweep.pdf` |
| Side-by-side held-out confusion matrices | `figures/svm/confusion_comparison.pdf` |
| Wider sensitivity figures | `figures/svm/wide_cv/` |

Figures are also saved as PNGs. Synthetic runs write under `results/svm_synthetic/` and `figures/svm_synthetic/`.
