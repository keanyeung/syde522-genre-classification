"""The four models compared in the paper, with the grid each one is tuned over.

Exp 1 (compare_models) and Exp 5 (feature_ablation) read this registry, so a
grid changed here changes it everywhere. The SVM grids are the wide grids from
Jarryd's svm_sweep.py, the ones svm_fixed_holdout.py tunes over, so Exp 1's SVM
rows reproduce his fixed-holdout results.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from experiments.svm_sweep import WIDE_LINEAR_C, WIDE_RBF_C, WIDE_RBF_GAMMA

# ---- Exp 2: perceptron ----
PERCEPTRON_ETA = [0.001, 0.01, 0.1, 1.0]
PERCEPTRON_ALPHA = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]       # 0 means no penalty
PERCEPTRON_EPOCHS = [1, 2, 5, 10, 20, 50, 100]
PERCEPTRON_SHUFFLE_SEED = 0   # variability comes from the 5 split seeds

# ---- kNN ----
KNN_K = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]
KNN_WEIGHTS = ["uniform", "distance"]
KNN_P = [1, 2]                                        # 1 = Manhattan, 2 = Euclidean


def make_perceptron(eta0, alpha, max_iter):
    """tol=None: train for exactly max_iter epochs, so epochs is a real sweep
    variable and early stopping cannot interact with the learning rate."""
    return Perceptron(eta0=eta0, penalty="l2" if alpha > 0 else None, alpha=alpha,
                      max_iter=max_iter, tol=None, shuffle=True,
                      random_state=PERCEPTRON_SHUFFLE_SEED)


def make_linear_svm(C):
    return SVC(kernel="linear", C=C)


def make_rbf_svm(C, gamma):
    return SVC(kernel="rbf", C=C, gamma=gamma)


def make_knn(n_neighbors, weights, p):
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, p=p)


@dataclass(frozen=True)
class ModelSpec:
    label: str                 # name used in figures and tables (matches plot_style colours)
    factory: Callable
    grid: dict
    sweep_summary: Path        # cv_summary.csv from this model's own sweep, under results/

    @property
    def params(self):
        return sorted(self.grid)   # ParameterGrid order


QUICK_GRIDS = {   # small grids for --quick checks and tests ("scale" kept on purpose)
    "perceptron": {"eta0": [0.01, 1.0], "alpha": [0.0, 1e-3], "max_iter": [1, 5, 20]},
    "linear_svm": {"C": [0.1, 1]},
    "rbf_svm": {"C": [1, 10], "gamma": [0.1, "scale"]},
    "knn": {"n_neighbors": [5, 15], "weights": ["uniform", "distance"], "p": [2]},
}

MODELS = {
    "perceptron": ModelSpec(
        "Perceptron", make_perceptron,
        {"eta0": PERCEPTRON_ETA, "alpha": PERCEPTRON_ALPHA, "max_iter": PERCEPTRON_EPOCHS},
        Path("perceptron/cv_summary.csv")),
    "linear_svm": ModelSpec(
        "Linear SVM", make_linear_svm, {"C": WIDE_LINEAR_C},
        Path("svm/fixed_holdout/linear/wide_cv_summary.csv")),
    "rbf_svm": ModelSpec(
        "RBF SVM", make_rbf_svm, {"C": WIDE_RBF_C, "gamma": WIDE_RBF_GAMMA},
        Path("svm/fixed_holdout/rbf/wide_cv_summary.csv")),
    "knn": ModelSpec(
        "kNN", make_knn, {"n_neighbors": KNN_K, "weights": KNN_WEIGHTS, "p": KNN_P},
        Path("knn/cv_summary.csv")),
}
