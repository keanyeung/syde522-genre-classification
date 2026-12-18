"""Experiment 2: perceptron learning rate, L2 penalty and number of epochs.

Run from the repository root:
    .venv/bin/python -m experiments.perceptron_sweep           # full grid, 5 repeats
    .venv/bin/python -m experiments.perceptron_sweep --quick   # end-to-end check only

Grid: eta0 x alpha x epochs (see experiments/models.py). Fixed-holdout protocol
(experiments/common.py): every setting runs 5 repeats x 5 artist-grouped folds of
the 2,261 development tracks. The fixed test set is never used here.

Expected finding: with no penalty (alpha = 0) the learning rate has no effect.
The weights start at zero and every update is a multiple of eta0, so the weights
learned with any eta0 are eta0 times those learned with eta0 = 1 and the
predictions are identical. With an L2 penalty eta0 and alpha interact.
"""
import matplotlib
import numpy as np
import pandas as pd

from experiments import common
from experiments.models import MODELS, QUICK_GRIDS
from src import plot_style

NAME = "perceptron"
SPEC = MODELS["perceptron"]
LR_FIGURE_EPOCHS = 50          # epoch count shown in the learning-rate figure
CLASSIC = {"eta0": 1.0, "alpha": 0.0}   # textbook perceptron: eta = 1, no penalty
BEST_COLOR = "#46627a"


def alpha_label(alpha):
    return "No penalty" if alpha == 0 else rf"$\alpha$ = {alpha:g}"


def plot_learning_rate(rows, grid, name):
    """Validation macro-F1 against eta0, one line per penalty strength."""
    epochs = LR_FIGURE_EPOCHS if LR_FIGURE_EPOCHS in grid["max_iter"] else max(grid["max_iter"])
    rows = rows[rows["max_iter"] == epochs]
    alphas = sorted(grid["alpha"])
    colors = matplotlib.colormaps["viridis"](np.linspace(0, 0.85, len(alphas)))
    fig, ax = plot_style.new_figure(height=2.6)
    for alpha, color in zip(alphas, colors):
        common.plot_curve(ax, rows[rows["alpha"] == alpha], "eta0", "val_f1",
                          alpha_label(alpha), color, plot_style.VAL_STYLE)
    ax.set(xscale="log", xlabel=r"Learning rate $\eta$", ylabel="Validation macro-F1",
           title=f"Perceptron learning rate ({epochs} epochs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=3, frameon=False,
              title="Shading shows 95% bootstrap intervals over seeds")
    common.save_figure(fig, name, "learning_rate")


def plot_epochs(rows, grid, best, name):
    """Training and validation macro-F1 against epochs for the classic perceptron
    and for the setting with the best mean validation score."""
    curves = [("Classic", CLASSIC, plot_style.MODEL_COLORS["Perceptron"])]
    best_pair = {"eta0": best["eta0"], "alpha": best["alpha"]}
    # With no penalty eta0 has no effect, so the best setting is the classic one.
    if best["alpha"] != 0:
        label = rf"Best ($\eta$ = {best['eta0']:g}, {alpha_label(best['alpha'])})"
        curves.append((label, best_pair, BEST_COLOR))
    fig, ax = plot_style.new_figure(height=2.6)
    for label, setting, color in curves:
        mask = (rows["eta0"] == setting["eta0"]) & (rows["alpha"] == setting["alpha"])
        if not mask.any():
            continue
        common.plot_curve(ax, rows[mask], "max_iter", "train_f1", f"{label}: training",
                          color, plot_style.TRAIN_STYLE)
        common.plot_curve(ax, rows[mask], "max_iter", "val_f1", f"{label}: validation",
                          color, plot_style.VAL_STYLE)
    ax.set(xscale="log", xlabel="Training epochs", ylabel="Macro-F1",
           title="Perceptron training epochs")
    common.plain_log_ticks(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    common.save_figure(fig, name, "epochs")


def run(df, grid, seeds, name=NAME):
    params = sorted(grid)
    results_dir = common.prepare_dirs(name)
    dev, test, folds = common.fixed_protocol(df, seeds)
    cv = common.run_grid(SPEC, df, folds, grid)
    summary = common.save_sweep(cv, params, results_dir)
    best = common.select_best(cv, params)
    pd.DataFrame([best]).to_csv(results_dir / "cv_winner.csv", index=False)
    rows = summary.reset_index()
    plot_learning_rate(rows, grid, name)
    plot_epochs(rows, grid, best, name)
    common.write_run_info(results_dir, df, seeds, model=SPEC.label, grid=grid,
                          **common.protocol_info(df, dev, test))
    return summary, best


def main():
    parser = common.base_parser(__doc__)
    args = parser.parse_args()
    df = common.load_checked(parser, args.csv)
    grid, seeds, name = common.run_settings(args, NAME, SPEC.grid, QUICK_GRIDS["perceptron"])
    print(f"Perceptron sweep: {len(seeds)} repeats, grid {grid}", flush=True)
    summary, best = run(df, grid, seeds, name)
    print("Best setting:", common.describe_setting(best),
          f"(validation macro-F1 {summary['val_f1_mean'].max():.3f})")
    print(f"Saved results/{name}/ and figures/{name}/")


if __name__ == "__main__":
    main()
