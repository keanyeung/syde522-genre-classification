"""End-to-end runs of each experiment on synthetic data with small grids."""
from experiments import common, compare_models, feature_ablation, knn_sweep, perceptron_sweep
from experiments.models import MODELS, QUICK_GRIDS
from src import config

SEEDS = [0, 1]


def output_files(root, name):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
            and name in path.as_posix()}


def test_perceptron_sweep_writes_summary_winner_and_figures(tracks, output_dirs):
    grid = QUICK_GRIDS["perceptron"]

    summary, best = perceptron_sweep.run(tracks, grid, SEEDS, name="perceptron")

    assert len(summary) == len(grid["eta0"]) * len(grid["alpha"]) * len(grid["max_iter"])
    assert set(best) == {"alpha", "eta0", "max_iter"}
    files = output_files(output_dirs, "perceptron")
    for expected in ["results/perceptron/cv_summary.csv", "results/perceptron/cv_winner.csv",
                     "figures/perceptron/learning_rate.pdf", "figures/perceptron/epochs.pdf"]:
        assert expected in files


def test_knn_sweep_writes_summary_and_figure(tracks, output_dirs):
    summary, best = knn_sweep.run(tracks, QUICK_GRIDS["knn"], SEEDS, name="knn")

    assert {"val_f1_mean", "val_f1_ci_low", "val_f1_ci_high"} <= set(summary.columns)
    assert best["n_neighbors"] in QUICK_GRIDS["knn"]["n_neighbors"]
    assert "figures/knn/neighbors.pdf" in output_files(output_dirs, "knn")


def test_feature_ablation_covers_every_feature_set_and_split(tracks, output_dirs):
    table = feature_ablation.run(tracks, "knn", QUICK_GRIDS["knn"], SEEDS, name="exp5")

    pairs = set(zip(table["feature_set"], table["split"]))
    assert pairs == {(f, s) for f in feature_ablation.FEATURE_SETS for s in feature_ablation.SPLITS}
    assert (config.RESULTS_DIR / "exp5" / "table2.csv").exists()


def test_compare_models_scores_all_four_models_on_the_test_set(tracks, output_dirs):
    table = compare_models.run(tracks, QUICK_GRIDS, SEEDS, name="exp1")

    assert table["model"].tolist() == [spec.label for spec in MODELS.values()]
    assert table["test_f1"].between(0, 1).all()
    assert (table["test_f1_ci_low"] <= table["test_f1"]).all()
    assert "figures/exp1/confusion_comparison.pdf" in output_files(output_dirs, "exp1")


def test_test_predictions_cover_exactly_the_fixed_test_tracks(tracks, fixed_split):
    dev, test, _ = common.fixed_protocol(tracks, SEEDS)

    predictions = common.fit_and_predict_test(MODELS["linear_svm"], {"C": 1.0}, tracks, dev, test)

    assert set(predictions["track_id"]) == fixed_split
