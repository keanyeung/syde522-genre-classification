"""Shared evaluation loops. Every result row records seed/fold so we can compute
mean +/- std and error bars later."""
import time

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from . import config as C
from .data import make_preprocessor, split


def _scores(model, X, y, prefix):
    pred = model.predict(X)
    return {f"{prefix}_acc": accuracy_score(y, pred),
            f"{prefix}_f1": f1_score(y, pred, average="macro")}


def cross_validate(estimator, df, feature_set="all_audio", seeds=C.SEEDS,
                   group_by_artist=True, **tags):
    """Use for parameter sweeps (Exp 2-4, kNN, Exp 5).
    Only touches the dev portion; the test set is never used here.
    Extra keyword args (e.g. C=1.0) are stored as columns for plotting."""
    rows = []
    y = df[C.LABEL]
    for seed in seeds:
        s = split(df, seed, group_by_artist)
        for k, (tr, va) in enumerate(s["folds"]):
            model = make_pipeline(make_preprocessor(feature_set), clone(estimator))
            t0 = time.perf_counter()
            model.fit(df.iloc[tr], y.iloc[tr])
            row = {"seed": seed, "fold": k, "fit_seconds": time.perf_counter() - t0, **tags}
            row.update(_scores(model, df.iloc[tr], y.iloc[tr], "train"))
            row.update(_scores(model, df.iloc[va], y.iloc[va], "val"))
            rows.append(row)
    return pd.DataFrame(rows)


def final_test(estimator, df, feature_set="all_audio", seeds=C.SEEDS,
               group_by_artist=True, **tags):
    """Use ONLY for Exp 1, after settings are chosen. Trains on all dev rows,
    scores the held-out test set once per seed."""
    rows, models = [], []
    y = df[C.LABEL]
    for seed in seeds:
        s = split(df, seed, group_by_artist)
        model = make_pipeline(make_preprocessor(feature_set), clone(estimator))
        model.fit(df.iloc[s["dev"]], y.iloc[s["dev"]])
        row = {"seed": seed, **tags}
        row.update(_scores(model, df.iloc[s["test"]], y.iloc[s["test"]], "test"))
        rows.append(row)
        models.append((model, s["test"]))
    return pd.DataFrame(rows), models


def summarize(results, by):
    """Mean and std of every score column, grouped by the swept parameter(s)."""
    score_cols = [c for c in results.columns if c.endswith(("_acc", "_f1"))]
    return results.groupby(by)[score_cols].agg(["mean", "std"])
