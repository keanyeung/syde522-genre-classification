"""Experiment 1: perceptron vs linear SVM vs RBF SVM vs kNN on the held-out test set.

Run from the repository root:
    .venv/bin/python -m experiments.compare_models           # full grids, 5 seeds
    .venv/bin/python -m experiments.compare_models --quick   # end-to-end check only

For every model and every seed:
  1. cross-validate its full grid on that seed's development portion,
  2. pick the setting with the best mean validation macro-F1,
  3. refit it on the whole development portion and score the matching test set once.
All models see identical features, splits and seeds, so differences come from the
models. The test set is used only in step 3, after selection is finished.

table1.csv's val_* columns are scores on the same folds used for selection, so they
are slightly optimistic; the test_* columns are the unbiased comparison. Intervals
resample the 5 seeds, which are re-splits of the same tracks, so they measure
split-to-split variability rather than uncertainty about new data.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments import common
from experiments.models import MODELS, QUICK_GRIDS
from src import plot_style

NAME = "exp1_comparison"
TEST_SCORES = {"test_acc": ("Accuracy", "o"), "test_f1": ("Macro-F1", "s")}


def evaluate_model(key, df, grid, seeds, results_dir):
    """Tune one model per seed, then score it once on each seed's test set."""
    spec = MODELS[key]
    params = sorted(grid)
    out = results_dir / key
    out.mkdir(parents=True, exist_ok=True)
    cv = common.run_grid(spec, df, grid, seeds=seeds)
    winners = common.select_best_per_seed(cv, params)
    selected = common.selected_scores(cv, winners, params)
    test, predictions = common.evaluate_selected(spec, df, winners, params)
    selected = selected.merge(test[["seed", "test_acc", "test_f1"]], on="seed")
    cv.to_csv(out / "cv_folds.csv", index=False)
    selected.to_csv(out / "selected_by_seed.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    matrix = common.save_test_reports(predictions, out)
    row = {"model": spec.label, "settings_searched": len(cv.groupby(params)),
           "fit_seconds_mean": selected["fit_seconds"].mean()}
    for score in ("val_acc", "val_f1", "test_acc", "test_f1"):
        row.update(common.describe_seeds(selected, score))
    return row, matrix


def plot_test_scores(table, name):
    """Test accuracy and macro-F1 per model with 95% bootstrap intervals."""
    fig, ax = plot_style.new_figure(height=2.4)
    x = np.arange(len(table))
    for offset, (score, (label, marker)) in zip((-0.12, 0.12), TEST_SCORES.items()):
        means = table[f"{score}_mean"].to_numpy()
        errors = [means - table[f"{score}_ci_low"].to_numpy(),
                  table[f"{score}_ci_high"].to_numpy() - means]
        ax.errorbar(x + offset, means, yerr=errors, fmt=marker, color="black",
                    markerfacecolor="white" if score == "test_acc" else "black",
                    label=label, linestyle="none")
    ax.set_xticks(x, labels=table["model"])
    for tick, model in zip(ax.get_xticklabels(), table["model"]):
        tick.set_color(plot_style.MODEL_COLORS.get(model, "black"))
    ax.set(ylabel="Held-out test score", title="Algorithm comparison (test set)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, frameon=False,
              title="Error bars show 95% bootstrap intervals over seeds")
    common.save_figure(fig, name, "test_scores")


def plot_confusions(matrices, name):
    """2 x 2 grid of pooled held-out confusion matrices, one per model."""
    plot_style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(plot_style.FULL_WIDTH, 6.2),
                             sharex=True, sharey=True, layout="constrained")
    image = None
    for ax, (label, matrix) in zip(axes.flat, matrices.items()):
        image = common.draw_confusion(ax, matrix, label)
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.suptitle("Held-out test confusion (pooled over seeds)")
    common.add_percent_colorbar(fig, image, axes)
    common.save_figure(fig, name, "confusion_comparison")


def run(df, grids, seeds, name=NAME):
    results_dir = common.prepare_dirs(name)
    rows, matrices = [], {}
    for key in MODELS:
        print(f"  {MODELS[key].label}", flush=True)
        row, matrices[MODELS[key].label] = evaluate_model(key, df, grids[key], seeds,
                                                         results_dir)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "table1.csv", index=False)
    plot_test_scores(table, name)
    plot_confusions(matrices, name)
    common.write_run_info(results_dir, df, seeds, grids=grids)
    return table


def main():
    parser = common.base_parser(__doc__)
    args = parser.parse_args()
    df = common.load_checked(parser, args.csv)
    full = {key: spec.grid for key, spec in MODELS.items()}
    grids, seeds, name = common.run_settings(args, NAME, full, QUICK_GRIDS)
    print(f"Algorithm comparison: {len(seeds)} seeds", flush=True)
    table = run(df, grids, seeds, name)
    columns = ["model", "val_f1_mean", "test_acc_mean", "test_f1_mean",
               "test_f1_ci_low", "test_f1_ci_high"]
    print(table[columns].round(3).to_string(index=False))
    print(f"Saved results/{name}/ and figures/{name}/")


if __name__ == "__main__":
    main()
