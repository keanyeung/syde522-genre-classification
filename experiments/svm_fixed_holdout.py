"""Tune both SVMs with one fixed primary-artist holdout, then score them."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from src import config, plot_style
from src.data import load_clean, make_preprocessor, split
from src.evaluate import summarize
from .svm_sweep import (
    MODEL_NAMES, cv_intervals, draw_confusion, parameter_grid,
    plot_confusion_comparison, plot_sweep, validate_clean_data,
)
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HOLDOUT_SEED = 0
RUN_PATH = Path("svm/fixed_holdout")


def tune(dev, folds, kernel, jobs):
    grid = parameter_grid(kernel, wide=True)
    pipeline = make_pipeline(make_preprocessor(), SVC(kernel=kernel))
    search = GridSearchCV(
        pipeline, {f"svc__{p}": values for p, values in grid.items()},
        scoring={"acc": "accuracy", "f1": "f1_macro"}, refit=False,
        cv=folds, return_train_score=True, n_jobs=jobs, error_score="raise",
    )
    search.fit(dev, dev[config.LABEL])
    results = search.cv_results_
    params = pd.DataFrame([
        {name: values[f"svc__{name}"] for name in grid} for values in results["params"]
    ])
    scores = []
    for idx in range(len(folds)):
        rows = params.assign(seed=config.SEEDS[idx // config.N_FOLDS],
                             fold=idx % config.N_FOLDS)
        for src, dst in [("train", "train"), ("test", "val")]:
            for metric in ("acc", "f1"):
                rows[f"{dst}_{metric}"] = results[f"split{idx}_{src}_{metric}"]
        scores.append(rows)
    winner = int(np.argmax(results["mean_test_f1"]))
    return clone(pipeline).set_params(**results["params"][winner]), pd.concat(scores), params.iloc[winner].to_dict()


def save_cv(cv, kernel, output, wide):
    grid = parameter_grid(kernel, wide)
    summary = summarize(cv, by=list(grid))
    intervals = cv_intervals(cv, list(grid))
    table = summary.copy()
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table.join(intervals).to_csv(output / ("wide_cv_summary.csv" if wide else "cv_summary.csv"))
    folder = RUN_PATH / kernel
    if wide and kernel == "rbf":
        folder /= "wide_cv"
    (config.FIGURES_DIR / folder).mkdir(parents=True, exist_ok=True)
    title = f"{MODEL_NAMES[kernel]} Model Selection"
    if wide and kernel == "rbf":
        title += " (Wide Grid)"
    plot_sweep(summary, intervals, kernel, grid, folder, title)


def test_intervals(test, predictions):
    """Percentile bootstrap over test artists, conditional on the fitted model."""
    artist, artists = pd.factorize(test[config.GROUP], sort=True)
    actual = pd.Categorical(test[config.LABEL], categories=config.GENRES).codes
    predicted = pd.Categorical(predictions, categories=config.GENRES).codes
    n = len(config.GENRES)
    matrices = np.zeros((len(artists), n, n), dtype=int)
    np.add.at(matrices, (artist, actual, predicted), 1)
    draw = np.random.default_rng(0).multinomial(len(artists), np.full(len(artists), 1 / len(artists)), size=5000)
    counts = (draw @ matrices.reshape(len(artists), -1)).reshape(-1, n, n)
    correct = counts.diagonal(axis1=1, axis2=2)
    denom = counts.sum(axis=1) + counts.sum(axis=2)
    f1 = np.divide(2 * correct, denom, out=np.zeros(denom.shape), where=denom > 0).mean(axis=1)
    acc = correct.sum(axis=1) / counts.sum(axis=(1, 2))
    return np.quantile(acc, [0.025, 0.975]), np.quantile(f1, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel cross-validation workers")
    args = parser.parse_args()
    df = load_clean()
    validate_clean_data(df)
    outer = split(df, HOLDOUT_SEED)
    dev, test = df.iloc[outer["dev"]], df.iloc[outer["test"]]
    assert set(dev[config.GROUP]).isdisjoint(test[config.GROUP])
    folds = [
        fold for seed in config.SEEDS
        for fold in StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=seed).split(
            dev, dev[config.LABEL], dev[config.GROUP])
    ]

    results = config.RESULTS_DIR / RUN_PATH
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"track_id": df["track_id"], "split": np.where(df.index.isin(test.index), "test", "development")}).to_csv(
        results / "holdout_split.csv", index=False)
    (results / "protocol.json").write_text(json.dumps({
        "outer_seed": HOLDOUT_SEED, "cv_seeds": config.SEEDS, "folds_per_repeat": config.N_FOLDS,
        "development_tracks": len(dev), "test_tracks": len(test),
        "development_artists": dev[config.GROUP].nunique(), "test_artists": test[config.GROUP].nunique(),
    }, indent=2) + "\n")

    winners = {}
    for kernel in MODEL_NAMES:
        print(f"Tuning {MODEL_NAMES[kernel]} on {len(dev)} development tracks", flush=True)
        model, cv, params = tune(dev, folds, kernel, args.jobs)
        output = results / kernel
        output.mkdir(exist_ok=True)
        cv.to_csv(output / "cv_folds.csv", index=False)
        save_cv(cv, kernel, output, wide=True)
        if kernel == "rbf":
            original = parameter_grid("rbf", wide=False)
            save_cv(cv[cv["C"].isin(original["C"]) & cv["gamma"].isin(original["gamma"])],
                    kernel, output, wide=False)
        winners[kernel] = (model, params)

    truth = test[config.LABEL]
    rows, matrices = [], {}
    for kernel, (model, params) in winners.items():
        output = results / kernel
        model.fit(dev, dev[config.LABEL])
        predicted = model.predict(test)
        acc_limits, f1_limits = test_intervals(test, predicted)
        score = {"kernel": kernel, **params, "test_accuracy": accuracy_score(truth, predicted),
                 "test_macro_f1": f1_score(truth, predicted, average="macro"),
                 "acc_ci_low": acc_limits[0], "acc_ci_high": acc_limits[1],
                 "f1_ci_low": f1_limits[0], "f1_ci_high": f1_limits[1]}
        rows.append(score)
        print(score, flush=True)
        matrix = confusion_matrix(truth, predicted, labels=config.GENRES)
        table = pd.DataFrame(matrix, index=config.GENRES, columns=config.GENRES)
        table.to_csv(output / "confusion_matrix.csv", index_label="actual")
        predictions = test[["track_id", config.GROUP, config.LABEL]].assign(predicted=predicted)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        pd.DataFrame(classification_report(truth, predicted, labels=config.GENRES,
                    output_dict=True, zero_division=0)).T.to_csv(output / "classification_report.csv")
        matrices[kernel] = matrix
        fig, ax = plot_style.new_figure(height=2.8)
        image = draw_confusion(ax, matrix, f"{MODEL_NAMES[kernel]} Test")
        fig.colorbar(image, ax=ax, label="Share of actual genre",
                     format=PercentFormatter(xmax=1, decimals=0), pad=0.03)
        plot_style.save(fig, f"{RUN_PATH}/{kernel}/confusion_matrix")
        plt.close(fig)

    pd.DataFrame(rows).to_csv(results / "comparison.csv", index=False)
    plot_confusion_comparison(matrices, RUN_PATH, synthetic=False)


if __name__ == "__main__":
    main()
