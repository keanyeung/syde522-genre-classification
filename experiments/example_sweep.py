"""Template for a parameter sweep. Copy to e.g. experiments/exp3_linear_svm.py.
Run from the repo root: python -m experiments.example_sweep
"""
import pandas as pd
from sklearn.svm import LinearSVC

from src import config as C, plot_style as P
from src.data import load_clean
from src.evaluate import cross_validate, summarize

df = load_clean()

# 1) Sweep one parameter; every value runs 5 seeds x 5 folds.
results = pd.concat([
    cross_validate(LinearSVC(C=c, max_iter=5000), df, C=c)
    for c in [0.01, 0.1, 1, 10, 100]
])
C.RESULTS_DIR.mkdir(exist_ok=True)
results.to_csv(C.RESULTS_DIR / "example_linear_svm_C.csv", index=False)

# 2) Mean +/- std per setting
summary = summarize(results, by="C")
print(summary.round(3))

# 3) Plot train vs validation with error bars
fig, ax = P.new_figure()
P.errorbar_curve(ax, summary, "train_acc", "Train", P.MODEL_COLORS["Linear SVM"], P.TRAIN_STYLE)
P.errorbar_curve(ax, summary, "val_acc", "Validation", P.MODEL_COLORS["Linear SVM"], P.VAL_STYLE)
ax.set_xscale("log")
ax.set_xlabel("Regularization parameter C")
ax.set_ylabel("Accuracy")
ax.legend()
P.save(fig, "example_linear_svm_C")
