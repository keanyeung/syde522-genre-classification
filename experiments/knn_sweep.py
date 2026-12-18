"""kNN sweep: number of neighbours, vote weighting and distance metric.

Run from the repository root:
    .venv/bin/python -m experiments.knn_sweep           # full grid, 5 repeats
    .venv/bin/python -m experiments.knn_sweep --quick   # end-to-end check only

Grid: k x weights x p (see experiments/models.py). Fixed-holdout protocol
(experiments/common.py): every setting runs 5 repeats x 5 artist-grouped folds of
the 2,261 development tracks. The fixed test set is never used here. Features are standardised
inside each training fold, so every feature contributes on the same scale.

Note for the paper: with distance weighting every training point is its own
nearest neighbour, so training macro-F1 is about 1.0 (exactly 1.0 unless two
training tracks share identical features but different genres). The figure
therefore shows the uniform-vote training curve.
"""
import pandas as pd

from experiments import common
from experiments.models import MODELS, QUICK_GRIDS
from src import plot_style

NAME = "knn"
SPEC = MODELS["knn"]
WEIGHT_COLORS = {"uniform": plot_style.MODEL_COLORS["kNN"], "distance": "#46627a"}
METRIC_NAMES = {1: "Manhattan", 2: "Euclidean"}
METRIC_LINES = {1: ":", 2: "-"}


def plot_neighbors(rows, grid, best, name):
    """Validation macro-F1 against k for every weighting/metric pair, plus the
    training curve of the best pair."""
    fig, ax = plot_style.new_figure(height=2.8)
    for weights in grid["weights"]:
        for p in grid["p"]:
            curve = rows[(rows["weights"] == weights) & (rows["p"] == p)]
            style = {**plot_style.VAL_STYLE, "linestyle": METRIC_LINES.get(p, "-")}
            label = f"{weights.capitalize()}, {METRIC_NAMES.get(p, f'p = {p}')}"
            common.plot_curve(ax, curve, "n_neighbors", "val_f1", label,
                              WEIGHT_COLORS.get(weights, "black"), style)
    # Distance weighting scores 1.0 on training data at every k, so show the
    # uniform-vote training curve instead: it shows overfitting at small k.
    train_curve = rows[(rows["weights"] == "uniform") & (rows["p"] == best["p"])]
    if not train_curve.empty:
        common.plot_curve(ax, train_curve, "n_neighbors", "train_f1",
                          f"Training (uniform, {METRIC_NAMES.get(best['p'], best['p'])})",
                          "#999999", plot_style.TRAIN_STYLE)
    ax.set(xscale="log", xlabel=r"Number of neighbours $k$", ylabel="Macro-F1",
           title="kNN neighbours, weighting and distance")
    common.plain_log_ticks(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False,
              title="Validation unless noted; shading shows 95% bootstrap intervals")
    common.save_figure(fig, name, "neighbors")


def run(df, grid, seeds, name=NAME):
    params = sorted(grid)
    results_dir = common.prepare_dirs(name)
    dev, test, folds = common.fixed_protocol(df, seeds)
    cv = common.run_grid(SPEC, df, folds, grid)
    summary = common.save_sweep(cv, params, results_dir)
    best = common.select_best(cv, params)
    pd.DataFrame([best]).to_csv(results_dir / "cv_winner.csv", index=False)
    plot_neighbors(summary.reset_index(), grid, best, name)
    common.write_run_info(results_dir, df, seeds, model=SPEC.label, grid=grid,
                          **common.protocol_info(df, dev, test))
    return summary, best


def main():
    parser = common.base_parser(__doc__)
    args = parser.parse_args()
    df = common.load_checked(parser, args.csv)
    grid, seeds, name = common.run_settings(args, NAME, SPEC.grid, QUICK_GRIDS["knn"])
    print(f"kNN sweep: {len(seeds)} repeats, grid {grid}", flush=True)
    summary, best = run(df, grid, seeds, name)
    print("Best setting:", common.describe_setting(best),
          f"(validation macro-F1 {summary['val_f1_mean'].max():.3f})")
    print(f"Saved results/{name}/ and figures/{name}/")


if __name__ == "__main__":
    main()
