"""Helpers shared by Exp 1, Exp 2, Exp 5 and the kNN sweep.

Generalised from experiments/svm_sweep.py so every model uses the same rules:
- a setting is chosen per seed by mean validation macro-F1 (ties keep grid order),
- variability is a 95% percentile bootstrap over the 5 seed means,
- confusion matrices use the same colours and rock/alt-rock highlight.
"""
import argparse
import json
import platform
import warnings
from importlib.metadata import version
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid

from src import config, plot_style
from src.data import load_clean
from src.evaluate import cross_validate, final_test, summarize

CONFIDENCE = 0.95
MAX_EXHAUSTIVE_SEEDS = 5     # 5**5 = 3125 resamples: enumerate them all
RANDOM_DRAWS = 10_000        # used only if more seeds are added later
SIMILAR_PAIR = ("rock", "alt-rock")
SCORES = ("train_acc", "train_f1", "val_acc", "val_f1")
PACKAGES = ("numpy", "pandas", "scikit-learn", "matplotlib")
QUICK_SEEDS = [0, 1]          # --quick: a fast end-to-end check, not a result


# ------------------------------------------------------------------ data
def base_parser(doc):
    """Arguments every experiment script shares."""
    parser = argparse.ArgumentParser(description=doc,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="Alternate cleaned CSV with the shared schema")
    parser.add_argument("--quick", action="store_true",
                        help="2 seeds and a small grid, written to <name>_quick/. "
                             "Checks the script runs; do not report these numbers.")
    return parser


def run_settings(args, name, full_grid, quick_grid):
    """(grid, seeds, output name) for a full or a --quick run."""
    if args.quick:
        return quick_grid, QUICK_SEEDS, f"{name}_quick"
    return full_grid, config.SEEDS, name


def load_checked(parser, csv=None):
    """Load the cleaned CSV and check it, turning problems into CLI errors."""
    from experiments.svm_sweep import validate_clean_data

    path = csv or config.CLEAN_CSV
    try:
        df = pd.read_csv(path) if csv else load_clean()
        validate_clean_data(df)
    except FileNotFoundError:
        parser.error(f"Cleaned dataset missing at {path}. Run `python -m scripts.clean_data`.")
    except ValueError as error:
        parser.error(str(error))
    return df


def prepare_dirs(name):
    """Create results/<name>/ and figures/<name>/; return the results path."""
    results = config.RESULTS_DIR / name
    results.mkdir(parents=True, exist_ok=True)
    (config.FIGURES_DIR / name).mkdir(parents=True, exist_ok=True)
    return results


def write_run_info(results_dir, df, seeds, **extra):
    info = {
        "genre_counts": df[config.LABEL].value_counts().to_dict(),
        "seeds": list(seeds), "folds": config.N_FOLDS,
        "test_fraction": config.TEST_FRACTION,
        "python": platform.python_version(),
        "packages": {package: version(package) for package in PACKAGES},
        **extra,
    }
    (results_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")


# ------------------------------------------------------------- sweeping
def run_grid(spec, df, grid=None, **cv_kwargs):
    """Cross-validate every setting in the grid. Never touches the test set."""
    grid = grid or spec.grid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        frames = [cross_validate(spec.factory(**params), df, **cv_kwargs, **params)
                  for params in ParameterGrid(grid)]
    return pd.concat(frames, ignore_index=True)


def select_best_per_seed(cv, params, score="val_f1"):
    """One row per seed: the setting with the highest mean validation score.
    In a tie the setting that came first in grid order wins."""
    means = cv.groupby(["seed", *params], sort=False, as_index=False)[score].mean()
    return (means.sort_values(score, ascending=False, kind="stable")
                 .drop_duplicates("seed")
                 .sort_values("seed")
                 .rename(columns={score: f"selected_{score}"})
                 .reset_index(drop=True))


def selected_scores(cv, best, params):
    """Per-seed mean CV scores of each seed's selected setting."""
    per_seed = cv.groupby(["seed", *params], as_index=False)[[*SCORES, "fit_seconds"]].mean()
    return best[["seed", *params]].merge(per_seed, on=["seed", *params], how="left")


def best_mean_setting(summary, params, score="val_f1_mean"):
    """The setting with the highest validation score averaged over all seeds."""
    row = summary.reset_index().sort_values(score, ascending=False, kind="stable").iloc[0]
    return {param: row[param] for param in params}


# ------------------------------------------------------------ statistics
def bootstrap_ci(values):
    """95% percentile bootstrap interval of the mean over the last axis (seeds)."""
    values = np.asarray(values, dtype=float)
    n = values.shape[-1]
    if n <= MAX_EXHAUSTIVE_SEEDS:
        draws = np.array(list(product(range(n), repeat=n)))
    else:
        draws = np.random.default_rng(0).integers(n, size=(RANDOM_DRAWS, n))
    means = values[..., draws].mean(axis=-1)
    tail = (1 - CONFIDENCE) / 2
    return np.quantile(means, [tail, 1 - tail], axis=-1)


def sweep_intervals(cv, params, scores=SCORES):
    """Bootstrap interval of each score for every setting (resampling seeds)."""
    by_seed = cv.groupby([*params, "seed"])[list(scores)].mean().unstack("seed")
    limits = pd.DataFrame(index=by_seed.index)
    for score in scores:
        low, high = bootstrap_ci(by_seed[score].to_numpy())
        limits[f"{score}_ci_low"] = low
        limits[f"{score}_ci_high"] = high
    return limits


def save_sweep(cv, params, results_dir):
    """Write raw folds and a mean/std/CI summary; return the flat summary."""
    cv.to_csv(results_dir / "cv_folds.csv", index=False)
    summary = summarize(cv, by=list(params))
    summary.columns = [f"{score}_{stat}" for score, stat in summary.columns]
    summary = summary.join(sweep_intervals(cv, params))
    summary.to_csv(results_dir / "cv_summary.csv")
    return summary


def describe_seeds(frame, column):
    """mean, std and bootstrap CI of one per-seed score column."""
    values = frame[column].to_numpy(dtype=float)
    low, high = bootstrap_ci(values)
    return {f"{column}_mean": values.mean(), f"{column}_std": values.std(ddof=1),
            f"{column}_ci_low": low, f"{column}_ci_high": high}


# ----------------------------------------------------------------- tests
def evaluate_selected(spec, df, best, params, **test_kwargs):
    """Refit each seed's selected setting on its full dev set; score its test set once."""
    scores, predictions = [], []
    for setting in best.to_dict("records"):
        seed = int(setting["seed"])
        chosen = {param: setting[param] for param in params}
        test, [(model, indices)] = final_test(spec.factory(**chosen), df, seeds=[seed],
                                              **test_kwargs, **chosen)
        scores.append(test)
        tracks = df.iloc[indices]
        predictions.append(pd.DataFrame({
            "seed": seed, "track_id": tracks["track_id"].to_numpy(),
            "actual": tracks[config.LABEL].to_numpy(), "predicted": model.predict(tracks),
        }))
    return pd.concat(scores, ignore_index=True), pd.concat(predictions, ignore_index=True)


def save_test_reports(predictions, results_dir):
    """Per-seed and pooled classification reports and confusion matrices."""
    genres = config.GENRES
    reports, pooled = [], None
    for seed, rows in [*predictions.groupby("seed"), ("pooled", predictions)]:
        report = classification_report(rows["actual"], rows["predicted"], labels=genres,
                                       output_dict=True, zero_division=0)
        reports.extend({"seed": seed, "label": label, **metrics}
                       for label, metrics in report.items() if isinstance(metrics, dict))
        matrix = confusion_matrix(rows["actual"], rows["predicted"], labels=genres)
        pd.DataFrame(matrix, index=genres, columns=genres).to_csv(
            results_dir / f"confusion_matrix_{seed}.csv", index_label="actual")
        pooled = matrix
    pd.DataFrame(reports).to_csv(results_dir / "classification_report.csv", index=False)
    return pooled


# --------------------------------------------------------------- figures
def save_figure(fig, name, stem):
    plot_style.save(fig, f"{name}/{stem}")
    plt.close(fig)


def plot_curve(ax, rows, x, score, label, color, style):
    """Mean score against x with the 95% bootstrap interval shaded.
    rows: a flat summary (summary.reset_index()) already filtered to one curve."""
    rows = rows.sort_values(x)
    ax.plot(rows[x], rows[f"{score}_mean"], label=label, color=color, **style)
    ax.fill_between(rows[x], rows[f"{score}_ci_low"], rows[f"{score}_ci_high"],
                    color=color, alpha=0.16, linewidth=0)


def plain_log_ticks(ax):
    """Label a log x-axis 1, 10, 100 instead of 10^0, 10^1, 10^2."""
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def draw_confusion(ax, matrix, title):
    """Row-normalised confusion matrix with the rock/alt-rock cells outlined."""
    support = matrix.sum(axis=1, keepdims=True)
    rates = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float),
                      where=support > 0)
    display = ConfusionMatrixDisplay(rates, display_labels=config.GENRES)
    display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False,
                 xticks_rotation=35, im_kw={"vmin": 0, "vmax": 1})
    ax.grid(False)
    ax.set(xlabel="Predicted genre", ylabel="Actual genre", title=title)
    first, second = (config.GENRES.index(genre) for genre in SIMILAR_PAIR)
    for row, col in [(first, second), (second, first)]:
        ax.add_patch(Rectangle((col - 0.47, row - 0.47), 0.94, 0.94, fill=False,
                               edgecolor=plot_style.MODEL_COLORS["Linear SVM"], linewidth=1))
    return display.im_


def add_percent_colorbar(fig, image, axes):
    fig.colorbar(image, ax=axes, label="Share of actual genre",
                 format=PercentFormatter(xmax=1, decimals=0), pad=0.03)
