"""Non-destructive plot re-theming script matching DESIGN.md (NV-DS-01).

Regenerates the four evaluation figures in static/plots/ using the already
trained models/collision_model.joblib, models/metrics.json, and data/collisions.csv
without modifying or overwriting any trained model weights or metrics.

Run:  python src/retheme_plots.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import ALL_FEATURES, build_features, predict_bundle  # noqa: E402
from physics import CLASSES  # noqa: E402

SEED = 42

# Dark Scientific Editorial palette (DESIGN.md / static/tokens.css)
BG = "#0A100F"
PANEL = "#16251E"
RECESSED = "#101A16"
TEXT_PRIMARY = "#E4EAE5"
TEXT_SECONDARY = "#A4B3A8"
RADAR = "#9DBD87"
AMBER = "#D3A16B"
SPINE = "#273F33"

CMAP_RADAR = LinearSegmentedColormap.from_list(
    "neurova_radar",
    [RECESSED, "#22392D", "#4A6E57", RADAR],
)

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "text.color": TEXT_PRIMARY,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.8,
    "grid.color": SPINE,
    "grid.linewidth": 0.6,
    "grid.linestyle": ":",
    "font.family": "monospace",
    "font.size": 9.5,
})


class _EndToEndClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper exposing the stacked bundle over base ALL_FEATURES for permutation importance."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.classes_ = np.arange(len(CLASSES))

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return predict_bundle(self.bundle, X)["pred_idx"]

    def predict_proba(self, X):
        return predict_bundle(self.bundle, X)["proba"]


def _style_axes(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_color(SPINE)
    ax.spines["right"].set_color(SPINE)
    ax.grid(True, axis=grid_axis, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, length=3, width=0.8)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cmn, cmap=CMAP_RADAR, vmin=0, vmax=1)
    short_labels = ["PERFECT\nMERGER", "PARTIAL\nEROSION", "CATASTROPHIC\nDISRUPTION", "HIT-AND-\nRUN"]
    ax.set_xticks(range(4), short_labels, fontsize=7.5)
    ax.set_yticks(range(4), short_labels, fontsize=7.5)
    ax.set_xlabel("PREDICTED REGIME", labelpad=8, fontsize=8.5)
    ax.set_ylabel("ACTUAL REGIME", labelpad=8, fontsize=8.5)
    for i in range(4):
        for j in range(4):
            val = cmn[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center", fontsize=9, fontweight="bold",
                color=BG if val > 0.52 else TEXT_PRIMARY,
            )
    ax.set_title("PLT.01 // CONFUSION MATRIX (ROW-NORMALISED)", loc="left", fontsize=9.5, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.outline.set_edgecolor(SPINE)
    cbar.outline.set_linewidth(0.8)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(names: list[str], means: np.ndarray, stds: np.ndarray, path: Path) -> None:
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    _style_axes(ax, grid_axis="x")
    y = np.arange(len(order))
    ordered_names = [n.upper() for n in np.array(names)[order]]
    ax.barh(
        y, means[order], xerr=stds[order],
        color=RADAR, edgecolor=BG, linewidth=0.5,
        ecolor=AMBER, capsize=2, height=0.68,
    )
    ax.set_yticks(y, ordered_names, fontsize=7.5)
    ax.set_xlabel("DROP IN MACRO-F1 WHEN SHUFFLED", labelpad=8, fontsize=8.5)
    ax.set_title("PLT.02 // PERMUTATION FEATURE IMPORTANCE", loc="left", fontsize=9.5, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regression(
    y_true: np.ndarray, y_pred: np.ndarray, p10: np.ndarray, p90: np.ndarray, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _style_axes(ax, grid_axis="both")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_true), size=min(280, len(y_true)), replace=False)
    yerr = np.vstack([np.maximum(y_pred[idx] - p10[idx], 0), np.maximum(p90[idx] - y_pred[idx], 0)])
    ax.errorbar(y_true[idx], y_pred[idx], yerr=yerr, fmt="none", ecolor=AMBER, alpha=0.22, lw=0.9)
    ax.scatter(y_true, y_pred, s=5, alpha=0.28, color=RADAR, edgecolors="none", rasterized=True)
    ax.plot([0, 1], [0, 1], "--", color=AMBER, lw=1.2, label="IDEAL FIT (Y = X)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("ACTUAL LARGEST-REMNANT FRACTION", labelpad=8, fontsize=8.5)
    ax.set_ylabel("PREDICTED (WITH P10-P90 BANDS)", labelpad=8, fontsize=8.5)
    ax.set_title("PLT.03 // REMNANT MASS REGRESSION (TEST SET)", loc="left", fontsize=9.5, pad=10)
    leg = ax.legend(loc="upper left", frameon=True, facecolor=RECESSED, edgecolor=SPINE, fontsize=8)
    for text in leg.get_texts():
        text.set_color(AMBER)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distribution(counts: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    _style_axes(ax, grid_axis="y")
    labels = ["PERFECT\nMERGER", "PARTIAL\nEROSION", "CATASTROPHIC\nDISRUPTION", "HIT-AND-\nRUN"]
    bars = ax.bar(labels, counts, color=RADAR, edgecolor=BG, linewidth=0.8, width=0.56)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{int(count):,}",
            ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY,
        )
    ax.set_ylim(0, max(counts) * 1.16)
    ax.set_ylabel("SAMPLES (TRAIN SPLIT)", labelpad=8, fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("PLT.04 // TRAINING REGIME DISTRIBUTION", loc="left", fontsize=9.5, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    metrics_path = ROOT / "models" / "metrics.json"
    model_path = ROOT / "models" / "collision_model.joblib"
    data_path = ROOT / "data" / "collisions.csv"
    plots_dir = ROOT / "static" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = joblib.load(model_path)

    df = pd.read_csv(data_path)
    y_cls = df["outcome"].to_numpy()
    y_reg = df["largest_remnant_fraction"].to_numpy()
    X = build_features(df)

    _, X_te, yc_tr, yc_te, _, yr_te = train_test_split(
        X, y_cls, y_reg, test_size=0.2, stratify=y_cls, random_state=SEED
    )

    cm = np.asarray(metrics["confusion_matrix"], dtype=float)
    plot_confusion(cm, plots_dir / "confusion_matrix.png")

    pred_out = predict_bundle(bundle, X_te)
    plot_regression(yr_te, pred_out["remnant"], pred_out["p10"], pred_out["p90"], plots_dir / "remnant_regression.png")

    plot_distribution(np.bincount(yc_tr, minlength=4), plots_dir / "class_distribution.png")

    sample = np.random.default_rng(SEED).choice(len(X_te), size=min(2500, len(X_te)), replace=False)
    e2e = _EndToEndClassifier(bundle)
    imp = permutation_importance(
        e2e, X_te.iloc[sample], yc_te[sample],
        n_repeats=5, scoring="f1_macro", random_state=SEED, n_jobs=1,
    )
    plot_importance(ALL_FEATURES, imp.importances_mean, imp.importances_std, plots_dir / "feature_importance.png")
    print("Re-themed 4 plots in", plots_dir)


if __name__ == "__main__":
    main()
