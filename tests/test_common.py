"""Unit tests for the shared protocol, selection, statistics and model helpers."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline

from experiments import common, feature_ablation
from experiments.models import MODELS, make_perceptron
from src import config
from src.data import make_preprocessor

SEEDS = [0, 1]


def fold_scores(rows, params=("C",)):
    """rows: (seed, *param values, val_f1) -> a cv-shaped frame, two folds per row."""
    frame = []
    for row in rows:
        seed, *values, score = row
        for fold in (0, 1):
            frame.append({"seed": seed, "fold": fold, **dict(zip(params, values)),
                          "train_acc": 0.9, "train_f1": 0.9, "val_acc": score,
                          "val_f1": score, "fit_seconds": 0.01})
    return pd.DataFrame(frame)


# ------------------------------------------------------------- protocol
def test_fixed_protocol_uses_the_shared_test_tracks(tracks, fixed_split):
    dev, test, _ = common.fixed_protocol(tracks, SEEDS)

    assert set(tracks.iloc[test]["track_id"]) == fixed_split
    assert len(dev) + len(test) == len(tracks)


def test_fixed_protocol_keeps_artists_apart_everywhere(tracks):
    dev, test, folds = common.fixed_protocol(tracks, SEEDS)
    artists = tracks[config.GROUP].to_numpy()

    assert set(artists[dev]).isdisjoint(artists[test])
    assert len(folds) == len(SEEDS) * config.N_FOLDS
    for _, _, train, val in folds:
        assert set(artists[train]).isdisjoint(artists[val])
        assert set(train) | set(val) <= set(dev)


def test_random_folds_stay_inside_the_development_set(tracks):
    dev, _, folds = common.fixed_protocol(tracks, SEEDS, grouped=False)

    for _, _, train, val in folds:
        assert set(train) | set(val) <= set(dev)


def test_fixed_protocol_rejects_tracks_missing_from_the_split_file(tracks):
    extra = pd.concat([tracks, tracks.head(1).assign(track_id="not-in-file")],
                      ignore_index=True)

    with pytest.raises(ValueError, match="missing"):
        common.fixed_protocol(extra, SEEDS)


# ------------------------------------------------------------ selection
def test_select_best_picks_the_highest_mean_over_all_folds():
    cv = fold_scores([(0, 0.1, 0.5), (0, 1.0, 0.7), (1, 0.1, 0.8), (1, 1.0, 0.7)])

    assert common.select_best(cv, ["C"]) == {"C": 1.0}


def test_select_best_keeps_the_first_grid_setting_on_a_tie():
    cv = fold_scores([(0, 0.1, 0.8), (0, 1.0, 0.8), (0, 10.0, 0.8)])

    assert common.select_best(cv, ["C"]) == {"C": 0.1}


def test_select_best_returns_every_parameter():
    cv = fold_scores([(0, 1.0, 0.1, 0.6), (0, 1.0, "scale", 0.7)], params=("C", "gamma"))

    assert common.select_best(cv, ["C", "gamma"]) == {"C": 1.0, "gamma": "scale"}


def test_repeat_means_gives_one_row_per_repeat_for_the_chosen_setting():
    cv = fold_scores([(0, 0.1, 0.5), (0, 1.0, 0.7), (1, 0.1, 0.6), (1, 1.0, 0.9)])

    repeats = common.repeat_means(cv, {"C": 1.0})

    assert repeats["seed"].tolist() == [0, 1]
    assert repeats["val_f1"].tolist() == pytest.approx([0.7, 0.9])


# ----------------------------------------------------------- statistics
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


def test_perfect_test_predictions_score_one_with_a_zero_width_interval(tracks):
    predictions = pd.DataFrame({"track_id": tracks["track_id"],
                                config.GROUP: tracks[config.GROUP],
                                "actual": tracks[config.LABEL],
                                "predicted": tracks[config.LABEL]})

    scores = common.score_test_set(predictions)

    for key in ("test_acc", "test_acc_ci_low", "test_f1", "test_f1_ci_high"):
        assert scores[key] == pytest.approx(1.0)


# --------------------------------------------------------------- models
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
