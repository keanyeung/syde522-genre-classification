"""Shared figure style so both of our plots match in the paper.
IEEE two-column: one column is ~3.5 in wide, full width ~7.16 in."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C

COLUMN_WIDTH = 3.5
FULL_WIDTH = 7.16

# Same colour for each model in every figure.
MODEL_COLORS = {
    "Perceptron": "#1f77b4",
    "Linear SVM": "#ff7f0e",
    "RBF SVM": "#2ca02c",
    "kNN": "#9467bd",
}
TRAIN_STYLE = dict(linestyle="--", marker="o", markersize=3)
VAL_STYLE = dict(linestyle="-", marker="s", markersize=3)


def apply():
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2,
        "errorbar.capsize": 2,
    })


def new_figure(width=COLUMN_WIDTH, height=2.4):
    apply()
    return plt.subplots(figsize=(width, height))


def errorbar_curve(ax, summary, score="val_acc", label=None, color=None, style=VAL_STYLE):
    """summary: output of evaluate.summarize(results, by=<param>)."""
    x = summary.index.to_numpy()
    ax.errorbar(x, summary[(score, "mean")], yerr=summary[(score, "std")],
                label=label, color=color, **style)


def save(fig, name):
    C.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIGURES_DIR / f"{name}.pdf")
    fig.savefig(C.FIGURES_DIR / f"{name}.png")
