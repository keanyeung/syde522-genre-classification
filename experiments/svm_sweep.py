"""Run Experiments 3 and 4 with the team's shared Spotify evaluation protocol."""

import argparse
import json
import platform
from hashlib import file_digest
from importlib.metadata import version
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC

from src import config, plot_style
from src.data import load_clean
from src.evaluate import cross_validate, final_test, summarize

C_VALUES = [0.01, 0.1, 1, 10, 100]
GAMMA_VALUES = [0.001, 0.01, 0.1, 1, "scale"]
WIDE_LINEAR_C = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
WIDE_RBF_C = [0.001, 0.01, 0.1, 1, 3, 10, 30, 100, 1000]
WIDE_RBF_GAMMA = [0.0001, 0.001, 0.01, 0.03, 0.06, 0.1, 0.15, 0.3, 1, 10, "scale"]
EXPERIMENTS = {"linear": "exp3_linear", "rbf": "exp4_rbf"}
MODEL_NAMES = {"linear": "Linear SVM", "rbf": "RBF SVM"}


def validate_clean_data(df):
    """Check the cleaner's output contract before fitting any models."""
    features = config.FEATURE_SETS["all_audio"]
    columns = features["numeric"] + features["categorical"] + features["binary"]
    identifiers = ["track_id", config.GROUP, config.LABEL]
    missing = sorted(set(columns + identifiers) - set(df.columns))
    if missing:
        raise ValueError(f"Missing cleaned columns: {', '.join(missing)}")
    if df[identifiers].isna().any().any() or df[identifiers].astype(str).apply(
        lambda col: col.str.strip().eq("")
    ).any().any():
        raise ValueError("Track IDs, artist groups, and genre labels must be present.")
    if df["track_id"].astype(str).str.strip().duplicated().any():
        raise ValueError("Duplicate track IDs in cleaned data. Check with the cleaning owner.")

    observed = set(df[config.LABEL])
    expected = set(config.GENRES)
    if observed != expected:
        raise ValueError(f"Genre mismatch. Missing: {sorted(expected - observed)}. "
                         f"Unexpected: {sorted(observed - expected)}.")
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    invalid = values.columns[~np.isfinite(values.to_numpy(dtype=float)).all(axis=0)]
    if len(invalid):
        raise ValueError(f"Missing or non-finite feature values: {', '.join(invalid)}")
    if not values[features["binary"]].isin([0, 1]).all().all():
        raise ValueError("Binary features must be encoded as 0 or 1.")


def parameter_grid(kernel, wide):
    if kernel == "linear":
        return {"C": WIDE_LINEAR_C if wide else C_VALUES}
    return {"C": WIDE_RBF_C if wide else C_VALUES,
            "gamma": WIDE_RBF_GAMMA if wide else GAMMA_VALUES}


def sweep(df, kernel, grid):
    """Run the shared CV loop, then pick one setting within each outer split."""
    cv = pd.concat([
        cross_validate(SVC(kernel=kernel, **params), df, **params)
        for params in ParameterGrid(grid)
    ], ignore_index=True)
    summary = summarize(cv, by=list(grid))
    # In a tie, keep the first setting in grid order (smaller C first).
    best = (
        cv.groupby(["seed", *grid], sort=False, as_index=False)["val_f1"].mean()
        .sort_values("val_f1", ascending=False, kind="stable")
        .drop_duplicates("seed")
        .sort_values("seed")
        .rename(columns={"val_f1": "selected_cv_macro_f1"})
    )
    return cv, summary, best


def cv_intervals(cv, parameters):
    """Calculate percentile bootstrap intervals across seed means."""
    scores = ["train_f1", "val_f1"]
    by_seed = cv.groupby([*parameters, "seed"])[scores].mean().unstack("seed")
    n_seeds = by_seed[scores[0]].shape[1]
    if n_seeds <= 5:
        draws = np.array(list(product(range(n_seeds), repeat=n_seeds)))
    else:
        draws = np.random.default_rng(0).integers(n_seeds, size=(10_000, n_seeds))
    limits = pd.DataFrame(index=by_seed.index)
    for score in scores:
        means = by_seed[score].to_numpy()[:, draws].mean(axis=2)
        low, high = np.quantile(means, [0.025, 0.975], axis=1)
        limits[f"{score}_ci_low"] = low
        limits[f"{score}_ci_high"] = high
    return limits


def plot_sweep(summary, intervals, kernel, grid, figure_path, title):
    c_values = grid["C"]
    gammas = grid.get("gamma", [])
    wide_map = len(gammas) > len(GAMMA_VALUES)
    width = plot_style.FULL_WIDTH if wide_map else plot_style.COLUMN_WIDTH
    fig, ax = plot_style.new_figure(width=width, height=3.5 if wide_map else 2.4)
    color = plot_style.MODEL_COLORS[MODEL_NAMES[kernel]]
    if kernel == "linear":
        curves = summary.reindex(c_values)
        limits = intervals.reindex(c_values)
        for score, label, line_color, style in [
            ("train_f1", "Training", "#46627a", plot_style.TRAIN_STYLE),
            ("val_f1", "Validation", color, plot_style.VAL_STYLE),
        ]:
            ax.plot(c_values, curves[(score, "mean")], label=label, color=line_color, **style)
            ax.fill_between(c_values, limits[f"{score}_ci_low"], limits[f"{score}_ci_high"],
                            color=line_color, alpha=0.16, linewidth=0)
        ax.set(xscale="log", xlabel=r"Regularization parameter $C$", ylabel="Macro-F1")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2,
                  frameon=False, title="Shading shows 95% bootstrap intervals")
    else:
        scores = summary[("val_f1", "mean")].unstack("gamma").reindex(
            index=c_values, columns=gammas
        )
        values = scores.to_numpy()
        heatmap = ax.imshow(values, aspect="auto", origin="lower", cmap="viridis",
                            vmin=0, vmax=1, interpolation="nearest")
        ax.grid(False)
        ax.set_xticks(range(len(gammas)), labels=gammas)
        ax.set_yticks(range(len(c_values)), labels=c_values)
        ax.set(xlabel=r"Kernel parameter $\gamma$", ylabel=r"Regularization parameter $C$")
        ax.axvline(len(gammas) - 1.5, color="white", linewidth=1)
        for (row, col), score in np.ndenumerate(values):
            ax.text(col, row, f"{score:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if score < 0.46 else "black")
        row, col = np.unravel_index(values.argmax(), values.shape)
        ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96, fill=False,
                               edgecolor="white", linewidth=1.35))
        fig.colorbar(heatmap, ax=ax, label="Mean validation macro-F1", pad=0.04)

        peak = intervals.loc[(c_values[row], gammas[col])]
        ax.set_title(f"{title}\n"
                     f"Peak 95% interval [{peak['val_f1_ci_low']:.3f}, {peak['val_f1_ci_high']:.3f}]")
    if kernel == "linear":
        ax.set_title(title)
    plot_style.save(fig, f"{figure_path}/parameter_sweep")
    plt.close(fig)


def evaluate_selected(df, kernel, best):
    """Refit on each seed's full development set and score its matched test set."""
    scores, predictions = [], []
    for setting in best.to_dict("records"):
        seed = setting["seed"]
        params = {"C": setting["C"]}
        if kernel == "rbf":
            params["gamma"] = setting["gamma"]
        test, [(model, indices)] = final_test(SVC(kernel=kernel, **params), df,
                                              seeds=[seed], **params)
        test["selected_cv_macro_f1"] = setting["selected_cv_macro_f1"]
        scores.append(test)
        tracks = df.iloc[indices]
        predictions.append(pd.DataFrame({
            "seed": seed,
            "source_row": indices,
            "track_id": tracks["track_id"].to_numpy(),
            "actual": tracks[config.LABEL].to_numpy(),
            "predicted": model.predict(tracks),
        }))
    return pd.concat(scores, ignore_index=True), pd.concat(predictions, ignore_index=True)


def draw_confusion(ax, matrix, title):
    support = matrix.sum(axis=1, keepdims=True)
    rates = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float),
                      where=support > 0)
    display = ConfusionMatrixDisplay(rates, display_labels=config.GENRES)
    display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False,
                 xticks_rotation=35, im_kw={"vmin": 0, "vmax": 1})
    ax.grid(False)
    ax.set(xlabel="Predicted genre", ylabel="Actual genre", title=title)
    rock = config.GENRES.index("rock")
    alt_rock = config.GENRES.index("alt-rock")
    for row, col in [(rock, alt_rock), (alt_rock, rock)]:
        ax.add_patch(Rectangle((col - 0.47, row - 0.47), 0.94, 0.94, fill=False,
                               edgecolor=plot_style.MODEL_COLORS["Linear SVM"], linewidth=1))
    return display.im_


def plot_confusion_comparison(matrices, run_name, synthetic):
    plot_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.FULL_WIDTH, 3.1),
                             sharey=True, layout="constrained")
    for ax, (kernel, matrix) in zip(axes, matrices.items()):
        image = draw_confusion(ax, matrix, f"{MODEL_NAMES[kernel]} Test")
    axes[1].set_ylabel("")
    fig.suptitle("Synthetic fixture\nHeld-out test confusion" if synthetic
                 else "Held-out test confusion")
    fig.colorbar(image, ax=axes, label="Share of actual genre",
                 format=PercentFormatter(xmax=1, decimals=0), pad=0.03)
    plot_style.save(fig, f"{run_name}/confusion_comparison")
    plt.close(fig)


def save_test_reports(predictions, output, figure_path, title):
    genres = config.GENRES
    reports, pair_rows = [], []
    pooled_matrix = None
    for seed, rows in [*predictions.groupby("seed"), ("pooled", predictions)]:
        actual, predicted = rows["actual"], rows["predicted"]
        report = classification_report(actual, predicted, labels=genres,
                                       output_dict=True, zero_division=0)
        reports.extend(
            {"seed": seed, "label": label, **metrics}
            for label, metrics in report.items()
            if isinstance(metrics, dict)
        )
        matrix = confusion_matrix(actual, predicted, labels=genres)
        matrix_table = pd.DataFrame(matrix, index=genres, columns=genres)
        matrix_table.to_csv(output / f"confusion_matrix_{seed}.csv", index_label="actual")

        for source, target in [("rock", "alt-rock"), ("alt-rock", "rock")]:
            errors = matrix_table.loc[source, target]
            support = matrix_table.loc[source].sum()
            pair_rows.append({
                "seed": seed, "actual": source, "predicted": target,
                "count": errors, "actual_support": support,
                "rate": errors / support if support else np.nan,
            })
        if seed == "pooled":
            pooled_matrix = matrix

    pd.DataFrame(reports).to_csv(output / "classification_report.csv", index=False)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(output / "rock_alt_rock.csv", index=False)

    fig, ax = plot_style.new_figure(height=2.8)
    image = draw_confusion(ax, pooled_matrix, f"{title} Test")
    fig.colorbar(image, ax=ax, label="Share of actual genre",
                 format=PercentFormatter(xmax=1, decimals=0), pad=0.03)
    plot_style.save(fig, f"{figure_path}/confusion_matrix")
    plt.close(fig)
    return pairs.loc[pairs["seed"] == "pooled"], pooled_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=["linear", "rbf", "both"], default="both")
    parser.add_argument("--csv", type=Path, help="Alternate cleaned CSV with the shared schema")
    parser.add_argument("--synthetic", action="store_true", help="Label and isolate fixture outputs")
    parser.add_argument("--wide", action="store_true",
                        help="Run the wider sensitivity grid on development folds only")
    args = parser.parse_args()
    if args.synthetic and args.csv is None:
        parser.error("--synthetic requires an explicit --csv fixture.")
    path = args.csv or config.CLEAN_CSV
    try:
        df = pd.read_csv(path) if args.csv else load_clean()
        validate_clean_data(df)
    except FileNotFoundError:
        parser.error(f"Cleaned dataset missing at {path}. Use the team's cleaned CSV or a "
                     "separate fixture with --csv and --synthetic.")
    except ValueError as error:
        parser.error(str(error))

    run_name = "svm_synthetic" if args.synthetic else "svm"
    run_path = Path(run_name) / "wide_cv" if args.wide else Path(run_name)
    results_dir = config.RESULTS_DIR / run_path
    results_dir.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as source:
        dataset_hash = file_digest(source, "sha256").hexdigest()
    metadata = {
        "synthetic": args.synthetic, "development_only": args.wide,
        "csv": str(path.resolve()), "sha256": dataset_hash,
        "genre_counts": df[config.LABEL].value_counts().to_dict(),
        "features": config.FEATURE_SETS["all_audio"],
        "seeds": config.SEEDS, "folds": config.N_FOLDS, "test_fraction": config.TEST_FRACTION,
        "python": platform.python_version(),
        "packages": {package: version(package) for package in
                     ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
    }
    kernels = list(EXPERIMENTS) if args.kernel == "both" else [args.kernel]
    grids = {kernel: parameter_grid(kernel, args.wide) for kernel in kernels}
    sweeps = {}
    for kernel, grid in grids.items():
        print(f"Running cross-validation for {MODEL_NAMES[kernel]} ({run_path})", flush=True)
        sweeps[kernel] = sweep(df, kernel, grid)

    comparisons, matrices = [], {}
    for kernel, (cv, summary, best) in sweeps.items():
        grid = grids[kernel]
        figure_path = run_path / EXPERIMENTS[kernel]
        output = config.RESULTS_DIR / figure_path
        output.mkdir(parents=True, exist_ok=True)
        (config.FIGURES_DIR / figure_path).mkdir(parents=True, exist_ok=True)
        run_info = {**metadata, "kernel": kernel, "grid": grid}
        (output / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
        title = ("Synthetic fixture\n" if args.synthetic else "") + MODEL_NAMES[kernel]
        sweep_title = f"{title} Model Selection"
        if args.wide:
            sweep_title += " (Wide Grid)"

        cv.to_csv(output / "cv_folds.csv", index=False)
        flat_summary = summary.copy()
        flat_summary.columns = [f"{score}_{stat}" for score, stat in summary.columns]
        intervals = cv_intervals(cv, list(grid))
        flat_summary.join(intervals).to_csv(output / "cv_summary.csv")
        plot_sweep(summary, intervals, kernel, grid, figure_path, sweep_title)
        if args.wide:
            best.to_csv(output / "cv_winners_by_seed.csv", index=False)
            print(f"Saved development CV results to {output}", flush=True)
            continue

        test, predictions = evaluate_selected(df, kernel, best)
        test.to_csv(output / "test_by_seed.csv", index=False)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        rock_pair, matrices[kernel] = save_test_reports(predictions, output, figure_path, title)
        metrics = {"kernel": kernel, "synthetic": args.synthetic}
        for score in ["test_acc", "test_f1"]:
            metrics[f"{score}_mean"] = test[score].mean()
            metrics[f"{score}_std"] = test[score].std()
        for row in rock_pair.itertuples(index=False):
            direction = f"{row.actual}_to_{row.predicted}".replace("-", "_")
            for metric in ("count", "actual_support", "rate"):
                metrics[f"{direction}_{metric}"] = getattr(row, metric)
        pd.DataFrame([metrics]).to_csv(output / "test_summary.csv", index=False)
        comparisons.append(metrics)
        print(f"Saved {MODEL_NAMES[kernel]} outputs to {output}", flush=True)

    if args.kernel == "both" and not args.wide:
        pd.DataFrame(comparisons).to_csv(results_dir / "comparison.csv", index=False)
        plot_confusion_comparison(matrices, run_name, args.synthetic)


if __name__ == "__main__":
    main()
