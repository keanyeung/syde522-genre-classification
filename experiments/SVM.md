# Experiments 3 and 4

Run from the repository root with Python 3.11 or newer. The local setup was verified with Python 3.13.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m experiments.svm_sweep --kernel both
```

Both experiments read Kean's tracked `data/processed/tracks_clean.csv` by default. Use the same cleaned file and row order as the other experiments. An alternate copy can be passed with `--csv PATH`. The runner checks for the expected columns, exactly the configured genres, unique track IDs, artist groups, finite features, and binary encodings before fitting. The genres are classical, hip-hop, metal, rock, and alt-rock.

To run one experiment, use `--kernel linear` for Experiment 3 or `--kernel rbf` for Experiment 4. For a synthetic CSV that follows the same schema, pass `--csv PATH --synthetic`. Synthetic results go to `results/svm_synthetic/` and `figures/svm_synthetic/`. This keeps fixture output apart from the project measurements.

## Shared features and splits

Both kernels use `all_audio` from `src/config.py`. The continuous inputs are popularity, duration, danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, and tempo. Key and time signature are one-hot encoded. Mode and explicit are binary. Artist is used to group tracks for splitting, and track IDs are used for duplicate checks and prediction tracing.

The shared split takes one stratified, artist-grouped fold as an approximately 20% test set for each of the five seeds (0–4). The remaining tracks are split into five stratified, artist-grouped CV folds per seed. Each fold fits a fresh Scikit-learn pipeline with the team's preprocessor and the SVM. The numeric scaler and categorical encoder learn their parameters from the fold's training tracks. Each final refit learns preprocessing again from its full development set. Keeping primary artists together limits leakage from their tracks appearing on both sides of a split.

## Choosing hyperparameters

Both experiments use Scikit-learn's `SVC`, so the kernel is the main change. The linear kernel fits linear boundaries. The radial basis function (RBF) kernel can fit nonlinear boundaries. Larger `C` penalizes training errors more heavily. Larger numeric `gamma` makes the influence of a training point more local.

- **Experiment 3** tests `C` values of 0.01, 0.1, 1, 10, and 100 with the linear kernel.
- **Experiment 4** tests those same `C` values for each `gamma` in 0.001, 0.01, 0.1, 1, and `scale`. Scikit-learn computes `scale` from the transformed features supplied to that fit.

Each seed selects its setting by mean macro-F1 over its five validation folds. Macro-F1 gives each genre equal weight. Ties use the first grid entry, starting with smaller `C` and following the gamma order above. Selection stays inside each seed because tracks held out for one seed can appear in development for another. After selection, the shared evaluation helper refits the winner on that seed's full development set and scores its corresponding test set. The CV comparison plots summarize all 25 folds per setting for descriptive comparison. For the linear plot, the shading shows ±1 standard deviation across the five seed means. It describes variability, with one mean from five folds per seed.

## Reading the outputs

Each experiment writes a directory under `results/svm/` and saves PDF and PNG plots under `figures/svm/`, using the group's plot settings.

| Output | Contents |
| --- | --- |
| `cv_folds.csv`, `cv_summary.csv` | Training and validation accuracy and macro-F1 for every setting, with per-fold fit time and per-setting score means and standard deviations |
| `test_by_seed.csv`, `test_summary.csv` | Selected settings, their mean validation macro-F1, and held-out accuracy and macro-F1 by seed, plus test metric means and standard deviations |
| `classification_report.csv` | Per-genre precision, recall, F1, and support, along with macro and weighted averages, by seed and pooled |
| `confusion_matrix_*.csv`, `confusion_matrix.pdf` | Per-seed and pooled test counts, plus a plot of pooled row percentages |
| `rock_alt_rock.csv` | Both directions of rock/alt-rock confusion by seed and pooled, with counts, actual-class support, and rates as proportions |
| `test_predictions.csv`, `run_info.json` | Track-level test predictions, input CSV fingerprint, configuration, and library versions |
| `parameter_sweep.pdf` | Training and validation macro-F1 vs. `C` for linear SVM, and validation macro-F1 by `C` and `gamma` for RBF SVM |

Running both writes `results/svm/comparison.csv` with the test metrics and pooled pair rates side by side. To assess whether RBF separates the similar genres better, compare rock → alt-rock and alt-rock → rock individually on the matching seeds. Each rate is the number of those mistakes divided by the number of test tracks whose true label is the source genre. Read the two rates with each genre's recall and the full matrix, since a decrease in one pairwise error can come from predicting a third genre more often. Pooled counts represent test predictions across the five trials, where a track can appear more than once.

## Figures for the report

The figures follow the model-selection curves in Lecture 3 and Assignment 1, the RBF parameter map in Lecture 6, and the annotated blue confusion matrix in Assignment 3. They use the group's IEEE figure widths. Running both experiments produces all three report PDFs. The same files are also saved as PNG previews.

```sh
open figures/svm/exp3_linear/parameter_sweep.pdf \
     figures/svm/exp4_rbf/parameter_sweep.pdf \
     figures/svm/confusion_comparison.pdf
```

1. **Linear SVM model selection.** Mean training and validation macro-F1 vs. `C` on a log axis. Bands show ±1 standard deviation across seed means.
2. **RBF SVM model selection.** Each cell shows the mean validation macro-F1 for one evaluated setting. The outline marks the highest overall mean for the sweep. Each seed still selects its own settings using its development folds.
3. **Held-out confusion comparison.** Use this full-width figure to compare the kernels. Rows are actual genres and columns are predicted genres. Each row shows percentages of that actual genre, and orange outlines mark rock → alt-rock and alt-rock → rock.
