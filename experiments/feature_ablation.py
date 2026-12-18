"""Experiment 5: does the choice of input features change validation performance?

Run from the repository root (after the four sweeps, if using --model auto):
    .venv/bin/python -m experiments.feature_ablation                    # strongest model
    .venv/bin/python -m experiments.feature_ablation --model rbf_svm    # pick one
    .venv/bin/python -m experiments.feature_ablation --quick            # check only

Feature sets (src/config.py):
  all_audio          every track feature used in Exp 1-4
  reduced            the nine continuous audio descriptors only
  audio_plus_artist  all_audio plus a one-hot primary-artist column

Each set is run on the 2,261 fixed development tracks with two kinds of
5 repeats x 5-fold cross-validation:
  grouped  no artist appears in both training and validation (the protocol used
           everywhere else). Validation artists are unseen, so the artist column
           cannot help; this is the honest estimate.
  random   tracks are split at random, so validation shares artists with training.
           If audio_plus_artist only helps here, the model is memorising artists.

The model is re-tuned over its full grid for every (feature set, split) pair, and
one setting is chosen by mean validation macro-F1 over all 25 folds. Scores are
validation scores only (Table II); the fixed test set is never used. Selecting and
reporting on the same folds is slightly optimistic, but equally so for every pair.
"""
import numpy as np
import pandas as pd

from experiments import common
from experiments.models import MODELS, QUICK_GRIDS
from src import config, plot_style

NAME = "exp5_features"
FEATURE_SETS = {"all_audio": "All track features", "reduced": "Reduced audio",
                "audio_plus_artist": "All + artist"}
SPLITS = {"grouped": True, "random": False}
SPLIT_LABELS = {"grouped": "Artist-grouped split", "random": "Random split"}
RANDOM_SPLIT_COLOR = "#999999"


def strongest_model():
    """Model whose own sweep reached the highest mean validation macro-F1."""
    best = {}
    for key, spec in MODELS.items():
        path = config.RESULTS_DIR / spec.sweep_summary
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run every sweep first, or pass --model.")
        best[key] = pd.read_csv(path)["val_f1_mean"].max()
    return max(best, key=best.get), best


def run_condition(spec, df, grid, seeds, feature_set, split):
    params = sorted(grid)
    _, _, folds = common.fixed_protocol(df, seeds, grouped=SPLITS[split])
    cv = common.run_grid(spec, df, folds, grid, feature_set=feature_set)
    best = common.select_best(cv, params)
    tags = {"feature_set": feature_set, "split": split,
            "setting": common.describe_setting(best)}
    return cv.assign(**tags), common.repeat_means(cv, best).assign(**tags)


def summarize_conditions(selected):
    rows = []
    for (feature_set, split, setting), group in selected.groupby(
            ["feature_set", "split", "setting"], sort=False):
        rows.append({"feature_set": feature_set, "split": split, "setting": setting,
                     **common.describe_repeats(group, "val_acc"),
                     **common.describe_repeats(group, "val_f1")})
    return pd.DataFrame(rows)


def plot_ablation(table, model_label, name):
    """Grouped bars: validation macro-F1 per feature set, one bar per split."""
    fig, ax = plot_style.new_figure(height=2.6)
    x = np.arange(len(FEATURE_SETS))
    width = 0.38
    colors = {"grouped": plot_style.MODEL_COLORS.get(model_label, "black"),
              "random": RANDOM_SPLIT_COLOR}
    for offset, split in zip((-width / 2, width / 2), SPLITS):
        rows = table[table["split"] == split].set_index("feature_set").reindex(FEATURE_SETS)
        means = rows["val_f1_mean"].to_numpy()
        errors = [means - rows["val_f1_ci_low"].to_numpy(),
                  rows["val_f1_ci_high"].to_numpy() - means]
        ax.bar(x + offset, means, width, yerr=errors, label=SPLIT_LABELS[split],
               color=colors[split])
    ax.set_xticks(x, labels=list(FEATURE_SETS.values()))
    ax.set(ylabel="Validation macro-F1", ylim=(0, 1),
           title=f"Input features ({model_label})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, frameon=False,
              title="Error bars show 95% bootstrap intervals over seeds")
    common.save_figure(fig, name, "feature_ablation")


def run(df, model_key, grid, seeds, name=NAME):
    spec = MODELS[model_key]
    results_dir = common.prepare_dirs(name)
    folds, selected = [], []
    for feature_set in FEATURE_SETS:
        for split in SPLITS:
            print(f"  {feature_set} / {split}", flush=True)
            cv, chosen = run_condition(spec, df, grid, seeds, feature_set, split)
            folds.append(cv)
            selected.append(chosen)
    selected = pd.concat(selected, ignore_index=True)
    table = summarize_conditions(selected)
    pd.concat(folds, ignore_index=True).to_csv(results_dir / "cv_folds.csv", index=False)
    selected.to_csv(results_dir / "winner_by_repeat.csv", index=False)
    table.to_csv(results_dir / "table2.csv", index=False)
    plot_ablation(table, spec.label, name)
    common.write_run_info(results_dir, df, seeds, model=spec.label, grid=grid,
                          feature_sets={key: config.FEATURE_SETS[key] for key in FEATURE_SETS})
    return table


def main():
    parser = common.base_parser(__doc__)
    parser.add_argument("--model", choices=["auto", *MODELS], default="auto",
                        help="auto = model with the best validation score in its own sweep")
    args = parser.parse_args()
    df = common.load_checked(parser, args.csv)
    model = args.model
    if model == "auto":
        try:
            model, scores = strongest_model()
        except FileNotFoundError as error:
            parser.error(str(error))
        print("Best sweep validation macro-F1:", {k: round(v, 4) for k, v in scores.items()})
    grid, seeds, name = common.run_settings(args, NAME, MODELS[model].grid, QUICK_GRIDS[model])
    print(f"Feature ablation with {MODELS[model].label}: {len(seeds)} repeats", flush=True)
    table = run(df, model, grid, seeds, name)
    print(table[["feature_set", "split", "setting", "val_f1_mean", "val_f1_ci_low",
                 "val_f1_ci_high"]].round(3).to_string(index=False))
    print(f"Saved results/{name}/ and figures/{name}/")


if __name__ == "__main__":
    main()
