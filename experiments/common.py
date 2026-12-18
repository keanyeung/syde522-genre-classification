"""Helpers shared by Exp 1, Exp 2, Exp 5 and the kNN sweep.

Every script follows the team's fixed-holdout benchmark, the same protocol as
experiments/svm_fixed_holdout.py:
- one fixed test set, data/processed/fixed_holdout_split.csv (566 tracks, 176 artists),
- 5 repeats x 5-fold artist-grouped cross-validation on the other 2,261 tracks,
- one setting per model, chosen by validation macro-F1 averaged over all 25 folds
  (ties keep grid order), refit on the development set, test set scored once.
Sweep intervals resample the 5 repeat means; test intervals resample test artists.
"""
import argparse
import json
import platform
import time
import warnings
from importlib.metadata import version
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

from src import config, plot_style
from src.data import load_clean, make_preprocessor
from src.evaluate import summarize

FIXED_SPLIT_CSV = config.ROOT / "data" / "processed" / "fixed_holdout_split.csv"
CONFIDENCE = 0.95
MAX_EXHAUSTIVE_SEEDS = 5     # 5**5 = 3125 resamples: enumerate them all
RANDOM_DRAWS = 10_000        # used only if more repeats are added later
SIMILAR_PAIR = ("rock", "alt-rock")
SCORES = ("train_acc", "train_f1", "val_acc", "val_f1")
PACKAGES = ("numpy", "pandas", "scikit-learn", "matplotlib")
QUICK_SEEDS = [0, 1]          # --quick: a fast end-to-end check, not a result
N_JOBS = -1                   # parallel workers for grid settings (-1 = all cores)


# ------------------------------------------------------------------ CLI
def base_parser(doc):
    """Arguments every experiment script shares."""
    parser = argparse.ArgumentParser(description=doc,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="Alternate cleaned CSV with the shared schema")
    parser.add_argument("--quick", action="store_true",
                        help="2 repeats and a small grid, written to <name>_quick/. "
                             "Checks the script runs; do not report these numbers.")
    return parser


def run_settings(args, name, full_grid, quick_grid):
    """(grid, repeat seeds, output name) for a full or a --quick run."""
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
        "protocol": "fixed holdout (data/processed/fixed_holdout_split.csv)",
        "genre_counts": df[config.LABEL].value_counts().to_dict(),
        "cv_repeat_seeds": list(seeds), "folds_per_repeat": config.N_FOLDS,
        "python": platform.python_version(),
        "packages": {package: version(package) for package in PACKAGES},
        **extra,
    }
    (results_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")


# -------------------------------------------------------------- protocol
def fixed_protocol(df, seeds=config.SEEDS, grouped=True):
    """(dev, test, folds) as row positions in df, matching svm_fixed_holdout.py.

    dev/test come from the shared split file. folds = [(repeat seed, fold, train, val)]:
    for each seed, a 5-fold split of the development rows, artist-grouped unless
    grouped=False (only for the Exp 5 memorisation comparison)."""
    assignment = pd.read_csv(FIXED_SPLIT_CSV)
    split_of = df["track_id"].map(dict(zip(assignment["track_id"], assignment["split"])))
    if split_of.isna().any():
        raise ValueError(f"{int(split_of.isna().sum())} tracks are missing from "
                         f"{FIXED_SPLIT_CSV.name}; it no longer matches the cleaned data.")
    is_test = (split_of == "test").to_numpy()
    dev, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    y, groups = df[config.LABEL].to_numpy()[dev], df[config.GROUP].to_numpy()[dev]
    folds = []
    for seed in seeds:
        if grouped:
            parts = StratifiedGroupKFold(config.N_FOLDS, shuffle=True,
                                         random_state=seed).split(dev, y, groups)
        else:
            parts = StratifiedKFold(config.N_FOLDS, shuffle=True,
                                    random_state=seed).split(dev, y)
        folds.extend((seed, k, dev[tr], dev[va]) for k, (tr, va) in enumerate(parts))
    return dev, test, folds


def protocol_info(df, dev, test):
    return {"development_tracks": len(dev), "test_tracks": len(test),
            "test_artists": int(df.iloc[test][config.GROUP].nunique())}


# ------------------------------------------------------------- sweeping
def _scores(model, X, y, prefix):
    pred = model.predict(X)
    return {f"{prefix}_acc": accuracy_score(y, pred),
            f"{prefix}_f1": f1_score(y, pred, average="macro")}


def _cv_setting(estimator, df, folds, feature_set, tags):
    """Every fold for one setting. Runs in a worker process."""
    y = df[config.LABEL]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for seed, k, train, val in folds:
            model = make_pipeline(make_preprocessor(feature_set), clone(estimator))
            start = time.perf_counter()
            model.fit(df.iloc[train], y.iloc[train])
            rows.append({"seed": seed, "fold": k, "fit_seconds": time.perf_counter() - start,
                         **tags, **_scores(model, df.iloc[train], y.iloc[train], "train"),
                         **_scores(model, df.iloc[val], y.iloc[val], "val")})
    return rows


def run_grid(spec, df, folds, grid=None, feature_set="all_audio", jobs=None):
    """Cross-validate every setting in the grid on development folds only.
    Rows come back in grid order, so ties in select_best keep grid order."""
    grid = grid or spec.grid
    tasks = (delayed(_cv_setting)(spec.factory(**params), df, folds, feature_set, params)
             for params in ParameterGrid(grid))
    results = Parallel(n_jobs=N_JOBS if jobs is None else jobs)(tasks)
    return pd.DataFrame([row for rows in results for row in rows])


def select_best(cv, params, score="val_f1"):
    """The setting with the highest validation score averaged over every fold of
    every repeat (the rule in svm_fixed_holdout.py). Ties keep grid order."""
    means = cv.groupby(list(params), sort=False)[score].mean()
    key = means.idxmax()
    return dict(zip(params, key if len(params) > 1 else (key,)))


def repeat_means(cv, setting):
    """One row per repeat: the chosen setting's mean scores over that repeat's folds."""
    mask = np.logical_and.reduce([cv[param] == value for param, value in setting.items()])
    return cv[mask].groupby("seed", as_index=False)[[*SCORES, "fit_seconds"]].mean()


def describe_setting(setting):
    return ", ".join(f"{param}={value:g}" if isinstance(value, float) else f"{param}={value}"
                     for param, value in setting.items())


# ------------------------------------------------------------ statistics
def bootstrap_ci(values):
    """95% percentile bootstrap interval of the mean over the last axis (repeats)."""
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
    """Bootstrap interval of each score for every setting (resampling repeats)."""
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


def describe_repeats(frame, column):
    """mean, std and bootstrap CI of one per-repeat score column."""
    values = frame[column].to_numpy(dtype=float)
    low, high = bootstrap_ci(values)
    return {f"{column}_mean": values.mean(), f"{column}_std": values.std(ddof=1),
            f"{column}_ci_low": low, f"{column}_ci_high": high}


# ----------------------------------------------------------- test set
def fit_and_predict_test(spec, setting, df, dev, test, feature_set="all_audio"):
    """Refit the chosen setting on the whole development set; predict the test set once."""
    model = make_pipeline(make_preprocessor(feature_set), spec.factory(**setting))
    y = df[config.LABEL]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(df.iloc[dev], y.iloc[dev])
    tracks = df.iloc[test]
    return pd.DataFrame({"track_id": tracks["track_id"].to_numpy(),
                         config.GROUP: tracks[config.GROUP].to_numpy(),
                         "actual": tracks[config.LABEL].to_numpy(),
                         "predicted": model.predict(tracks)})


def score_test_set(predictions):
    """Test accuracy and macro-F1 with 95% intervals from resampling test artists,
    using the same function as svm_fixed_holdout.py."""
    from experiments.svm_fixed_holdout import test_intervals

    tracks = predictions.rename(columns={"actual": config.LABEL})
    (acc_low, acc_high), (f1_low, f1_high) = test_intervals(tracks, tracks["predicted"].to_numpy())
    return {"test_acc": accuracy_score(tracks[config.LABEL], tracks["predicted"]),
            "test_acc_ci_low": acc_low, "test_acc_ci_high": acc_high,
            "test_f1": f1_score(tracks[config.LABEL], tracks["predicted"], average="macro"),
            "test_f1_ci_low": f1_low, "test_f1_ci_high": f1_high}


def save_test_report(predictions, results_dir):
    """Classification report and confusion matrix for the fixed test set."""
    genres = config.GENRES
    report = classification_report(predictions["actual"], predictions["predicted"],
                                   labels=genres, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(results_dir / "classification_report.csv")
    matrix = confusion_matrix(predictions["actual"], predictions["predicted"], labels=genres)
    pd.DataFrame(matrix, index=genres, columns=genres).to_csv(
        results_dir / "confusion_matrix.csv", index_label="actual")
    return matrix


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
