"""Unit tests for the shared selection, statistics and model helpers."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline

from experiments import common, feature_ablation
from experiments.models import MODELS, make_perceptron
from src import config
from src.data import make_preprocessor


def fold_scores(rows):
    """rows: (seed, C, val_f1) -> a cv-shaped frame with two folds per row."""
    return pd.DataFrame([{"seed": seed, "fold": fold, "C": c, "val_f1": score}
                         for seed, c, score in rows for fold in (0, 1)])


def test_select_best_picks_highest_mean_score_for_each_seed():
    cv = fold_scores([(0, 0.1, 0.5), (0, 1.0, 0.7), (1, 0.1, 0.9), (1, 1.0, 0.6)])

    best = common.select_best_per_seed(cv, ["C"])

    assert best["seed"].tolist() == [0, 1]
    assert best["C"].tolist() == [1.0, 0.1]
    assert best["selected_val_f1"].tolist() == pytest.approx([0.7, 0.9])


def test_select_best_keeps_first_grid_setting_on_a_tie():
    cv = fold_scores([(0, 0.1, 0.8), (0, 1.0, 0.8), (0, 10.0, 0.8)])

    best = common.select_best_per_seed(cv, ["C"])

    assert best["C"].tolist() == [0.1]


def test_bootstrap_interval_brackets_the_mean_within_the_observed_range():
    values = np.array([0.60, 0.62, 0.65, 0.70, 0.71])

    low, high = common.bootstrap_ci(values)

    assert values.min() <= low <= values.mean() <= high <= values.max()


def test_bootstrap_interval_of_constant_scores_has_zero_width():
    low, high = common.bootstrap_ci(np.full(5, 0.8))

    assert low == pytest.approx(0.8) and high == pytest.approx(0.8)


def test_bootstrap_interval_works_row_wise_for_many_settings():
    values = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5]])

    low, high = common.bootstrap_ci(values)

    assert low.shape == (2,) and high.shape == (2,)
    assert low[1] == pytest.approx(0.5) and high[1] == pytest.approx(0.5)


def test_selected_scores_returns_the_chosen_setting_for_each_seed():
    cv = fold_scores([(0, 0.1, 0.5), (0, 1.0, 0.7)])
    cv = cv.assign(train_acc=0.9, train_f1=0.9, val_acc=cv["val_f1"], fit_seconds=0.01)
    best = common.select_best_per_seed(cv, ["C"])

    selected = common.selected_scores(cv, best, ["C"])

    assert selected.loc[0, "C"] == 1.0
    assert selected.loc[0, "val_f1"] == pytest.approx(0.7)


def test_perceptron_learning_rate_has_no_effect_without_a_penalty(tracks):
    """Zero-initialised weights scale with eta0, so predictions cannot change."""
    y = tracks[config.LABEL]
    predictions = [
        make_pipeline(make_preprocessor(), make_perceptron(eta0=eta0, alpha=0.0, max_iter=20))
        .fit(tracks, y).predict(tracks)
        for eta0 in (0.001, 1.0)
    ]

    assert (predictions[0] == predictions[1]).all()


def test_strongest_model_picks_the_best_sweep_score(output_dirs):
    for score, spec in zip([0.5, 0.6, 0.7, 0.4], MODELS.values()):
        path = config.RESULTS_DIR / spec.sweep_summary
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"val_f1_mean": [score - 0.1, score]}).to_csv(path, index=False)

    model, scores = feature_ablation.strongest_model()

    assert model == "rbf_svm"
    assert scores["rbf_svm"] == pytest.approx(0.7)


def test_strongest_model_reports_a_missing_sweep(output_dirs):
    with pytest.raises(FileNotFoundError, match="Run every sweep first"):
        feature_ablation.strongest_model()
