"""Experiment 1: perceptron vs linear SVM vs RBF SVM vs kNN on the fixed test set.

Run from the repository root:
    .venv/bin/python -m experiments.compare_models           # full grids, 5 repeats
    .venv/bin/python -m experiments.compare_models --quick   # end-to-end check only

Same fixed-holdout protocol as experiments/svm_fixed_holdout.py, for every model:
  1. cross-validate its full grid on the 2,261 development tracks
     (5 repeats x 5 artist-grouped folds),
  2. pick the one setting with the best mean validation macro-F1 over all 25 folds,
  3. refit it on all development tracks and score the 566-track test set once.
The SVM rows therefore reproduce results/svm/fixed_holdout/comparison.csv.

Intervals: validation intervals resample the 5 repeat means; test intervals
resample the 176 test artists (the same function as svm_fixed_holdout.py), so
they show how much the score depends on which artists happen to be in the test
set. The val_* columns are slightly optimistic because they come from the folds
used for selection; compare models on the test_* columns.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import ParameterGrid

from experiments import common
from experiments.models import MODELS, QUICK_GRIDS
from src import plot_style

NAME = "exp1_comparison"
TEST_SCORES = {"test_acc": ("Accuracy", "o"), "test_f1": ("Macro-F1", "s")}


def evaluate_model(key, df, grid, protocol, results_dir):
    """Tune one model on the development folds, then score it once on the test set."""
    spec, (dev, test, folds) = MODELS[key], protocol
    params = sorted(grid)
    out = results_dir / key
    out.mkdir(parents=True, exist_ok=True)
    cv = common.run_grid(spec, df, folds, grid)
    best = common.select_best(cv, params)
    repeats = common.repeat_means(cv, best)
    predictions = common.fit_and_predict_test(spec, best, df, dev, test)
    cv.to_csv(out / "cv_folds.csv", index=False)
    repeats.to_csv(out / "winner_by_repeat.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    matrix = common.save_test_report(predictions, out)
    row = {"model": spec.label, "setting": common.describe_setting(best),
           "settings_searched": len(ParameterGrid(grid)),
           "fit_seconds_mean": repeats["fit_seconds"].mean(),
           **common.describe_repeats(repeats, "val_acc"),
           **common.describe_repeats(repeats, "val_f1"),
           **common.score_test_set(predictions)}
    return row, matrix


def plot_test_scores(table, name):
    """Test accuracy and macro-F1 per model with 95% intervals over test artists."""
    fig, ax = plot_style.new_figure(height=2.4)
    x = np.arange(len(table))
    for offset, (score, (label, marker)) in zip((-0.12, 0.12), TEST_SCORES.items()):
        values = table[score].to_numpy()
        errors = [values - table[f"{score}_ci_low"].to_numpy(),
                  table[f"{score}_ci_high"].to_numpy() - values]
        ax.errorbar(x + offset, values, yerr=errors, fmt=marker, color="black",
                    markerfacecolor="white" if score == "test_acc" else "black",
                    label=label, linestyle="none")
    ax.set_xticks(x, labels=table["model"])
    for tick, model in zip(ax.get_xticklabels(), table["model"]):
        tick.set_color(plot_style.MODEL_COLORS.get(model, "black"))
    ax.set(ylabel="Fixed test-set score", title="Algorithm comparison (test set)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, frameon=False,
              title="Error bars: 95% bootstrap intervals over test artists")
    common.save_figure(fig, name, "test_scores")


def plot_confusions(matrices, n_test, name):
    """2 x 2 grid of test confusion matrices, one per model."""
    plot_style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(plot_style.FULL_WIDTH, 6.2),
                             sharex=True, sharey=True, layout="constrained")
    image = None
    for ax, (label, matrix) in zip(axes.flat, matrices.items()):
        image = common.draw_confusion(ax, matrix, f"{label} Test")
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.suptitle(f"Held-out test confusion ({n_test} test tracks)")
    common.add_percent_colorbar(fig, image, axes)
    common.save_figure(fig, name, "confusion_comparison")


def run(df, grids, seeds, name=NAME):
    results_dir = common.prepare_dirs(name)
    protocol = common.fixed_protocol(df, seeds)
    rows, matrices = [], {}
    for key in MODELS:
        print(f"  {MODELS[key].label}", flush=True)
        row, matrices[MODELS[key].label] = evaluate_model(key, df, grids[key], protocol,
                                                         results_dir)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "table1.csv", index=False)
    plot_test_scores(table, name)
    plot_confusions(matrices, len(protocol[1]), name)
    common.write_run_info(results_dir, df, seeds, grids=grids,
                          **common.protocol_info(df, protocol[0], protocol[1]))
    return table


def main():
    parser = common.base_parser(__doc__)
    args = parser.parse_args()
    df = common.load_checked(parser, args.csv)
    full = {key: spec.grid for key, spec in MODELS.items()}
    grids, seeds, name = common.run_settings(args, NAME, full, QUICK_GRIDS)
    print(f"Algorithm comparison: {len(seeds)} repeats", flush=True)
    table = run(df, grids, seeds, name)
    columns = ["model", "setting", "val_f1_mean", "test_acc", "test_f1",
               "test_f1_ci_low", "test_f1_ci_high"]
    print(table[columns].round(3).to_string(index=False))
    print(f"Saved results/{name}/ and figures/{name}/")


if __name__ == "__main__":
    main()
