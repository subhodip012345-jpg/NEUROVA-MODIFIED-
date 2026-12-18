"""Train, evaluate, and save the hierarchical planetary-collision models.

Run:  python src/train.py
Outputs:
    models/collision_model.joblib   hierarchical classifier + regime-conditional regressors
    models/metrics.json             all evaluation numbers used by the web app
    static/plots/*.png              NV-DS-01 figures shown in the web app
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_generator import generate
from features import (
    ALL_FEATURES,
    HR_HGB_FEATURES,
    HR_MLP_FEATURES,
    HR_REG_FEATURES,
    NONHR_CLF_HGB_FEATURES,
    NONHR_CLF_MLP_FEATURES,
    NONHR_REG_FEATURES,
    QUANTILE_LEVELS,
    RAW_FEATURES,
    HierarchicalCollisionClassifier,
    RegimeConditionalRegressor,
    build_features,
    build_nonhr_clf_features,
    compute_mixture_quantiles,
    derive_ood_safe_features,
    predict_bundle,
    probs_to_logits,
    probs_to_logp,
)
from physics import CLASSES, C_STAR_NOMINAL, HR_VELOCITY_NOMINAL, collision_quantities, outcome

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# Plot theme matching DESIGN.md (NV-DS-01 Dark Scientific Editorial)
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
SHORT_LABELS = ["PERFECT\nMERGER", "PARTIAL\nEROSION", "CATASTROPHIC\nDISRUPTION", "HIT-AND-\nRUN"]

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
    """Wrapper exposing the hierarchical bundle over base ALL_FEATURES for permutation importance."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.classes_ = np.arange(len(CLASSES))

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return predict_bundle(self.bundle, X, include_quantiles=False)["pred_idx"]

    def predict_proba(self, X):
        return predict_bundle(self.bundle, X, include_quantiles=False)["proba"]


def load_data(n: int) -> pd.DataFrame:
    path = ROOT / "data" / "collisions.csv"
    if path.exists():
        df = pd.read_csv(path)
        print(f"Loaded {len(df):,} rows from {path.name}")
        return df
    print("No dataset found, generating one ...")
    path.parent.mkdir(exist_ok=True)
    df = generate(n, SEED)
    df.to_csv(path, index=False)
    return df


def boundary_disagreement_rate(pred_cls: np.ndarray, remnant: np.ndarray) -> float:
    mismatch = (
        ((pred_cls == 0) & (remnant < 0.95))
        | ((pred_cls == 1) & ((remnant >= 0.95) | (remnant < 0.5)))
        | ((pred_cls == 2) & (remnant >= 0.5))
    )
    return float(np.mean(mismatch))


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
    ax.set_xticks(range(4), SHORT_LABELS, fontsize=7.5)
    ax.set_yticks(range(4), SHORT_LABELS, fontsize=7.5)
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
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_importance(names: list[str], means: np.ndarray, stds: np.ndarray, path: Path) -> None:
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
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
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_regression(
    y_true: np.ndarray, y_pred: np.ndarray, p10: np.ndarray, p90: np.ndarray, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _style_axes(ax, grid_axis="both")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_true), size=min(280, len(y_true)), replace=False)
    yerr = np.vstack([np.maximum(y_pred[idx] - p10[idx], 0), np.maximum(p90[idx] - y_pred[idx], 0)])
    ax.errorbar(y_true[idx], y_pred[idx], yerr=yerr, fmt="none", ecolor=AMBER, alpha=0.22, lw=0.9,
                label="P10-P90 BAND (SAMPLE)")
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
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_distribution(counts: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    _style_axes(ax, grid_axis="y")
    bars = ax.bar(SHORT_LABELS, counts, color=RADAR, edgecolor=BG, linewidth=0.8, width=0.56)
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
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _make_hr_estimators(quick: bool):
    mono = [1, -1, 1, 0]
    hr_hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150 if quick else 200,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        monotonic_cst=mono,
        random_state=SEED,
    )
    hr_mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.05,
            max_iter=300 if quick else 400,
            tol=1e-4,
            random_state=SEED,
        ),
    )
    return hr_hgb, hr_mlp


def _make_reg_estimators(quick: bool):
    reg_hr = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=250 if quick else 400,
        max_leaf_nodes=63,
        min_samples_leaf=8,
        random_state=SEED,
    )
    reg_nonhr = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=300 if quick else 450,
        max_leaf_nodes=63,
        min_samples_leaf=10,
        random_state=SEED,
    )
    return reg_hr, reg_nonhr


def _make_nonhr_clf_estimators(quick: bool):
    nonhr_hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200 if quick else 300,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=SEED,
    )
    nonhr_mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.05,
            max_iter=200 if quick else 350,
            tol=1e-4,
            random_state=SEED,
        ),
    )
    return nonhr_hgb, nonhr_mlp


def _fit_hierarchical_core(
    X_tr: pd.DataFrame,
    yc_tr: np.ndarray,
    yr_tr: np.ndarray,
    quick: bool,
    cv_folds: int = 5,
    fit_quantiles: bool = True,
) -> tuple[dict, dict]:
    """Fit hierarchical HR detector, regime-conditional regressors, non-HR classifier, and conformal delta."""
    X_ext = derive_ood_safe_features(X_tr)
    y_hr = (yc_tr == 3).astype(int)
    hr_mask = yc_tr == 3
    nonhr_mask = ~hr_mask

    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=SEED)
    reg_kf = KFold(cv_folds, shuffle=True, random_state=SEED)

    # 1. Binary Hit-and-Run detector (HGB + MLP + OOF logit calibration)
    hr_hgb, hr_mlp = _make_hr_estimators(quick)
    oof_hr_h = cross_val_predict(
        hr_hgb, X_ext[HR_HGB_FEATURES], y_hr, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    oof_hr_m = cross_val_predict(
        hr_mlp, X_ext[HR_MLP_FEATURES], y_hr, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    meta_hr = np.column_stack([probs_to_logits(oof_hr_h), probs_to_logits(oof_hr_m)])
    oof_p_hr = cross_val_predict(
        LogisticRegression(C=1.0), meta_hr, y_hr, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    hr_cal = LogisticRegression(C=1.0)
    hr_cal.fit(meta_hr, y_hr)
    hr_hgb.fit(X_ext[HR_HGB_FEATURES], y_hr)
    hr_mlp.fit(X_ext[HR_MLP_FEATURES], y_hr)

    # 2. Regime-conditional point & quantile regressors
    reg_hr, reg_nonhr = _make_reg_estimators(quick)
    oof_rem_hr = cross_val_predict(
        reg_hr, X_ext.loc[hr_mask, HR_REG_FEATURES], yr_tr[hr_mask], cv=reg_kf, n_jobs=1
    )
    oof_rem_nh = cross_val_predict(
        reg_nonhr, X_ext.loc[nonhr_mask, NONHR_REG_FEATURES], yr_tr[nonhr_mask], cv=reg_kf, n_jobs=1
    )
    reg_hr.fit(X_ext.loc[hr_mask, HR_REG_FEATURES], yr_tr[hr_mask])
    reg_nonhr.fit(X_ext.loc[nonhr_mask, NONHR_REG_FEATURES], yr_tr[nonhr_mask])

    levels = QUANTILE_LEVELS
    q_hr_models: dict[float, HistGradientBoostingRegressor] = {}
    q_nh_models: dict[float, HistGradientBoostingRegressor] = {}
    oof_q_hr = np.zeros((int(hr_mask.sum()), len(levels)), dtype=float)
    oof_q_nh = np.zeros((int(nonhr_mask.sum()), len(levels)), dtype=float)

    q_iter_hr = 200 if quick else 300
    q_iter_nh = 250 if quick else 350
    for j, q in enumerate(levels):
        need_for_stack = q in (0.10, 0.50, 0.90)
        if not fit_quantiles and not need_for_stack:
            continue
        mn = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, learning_rate=0.05,
            max_iter=q_iter_nh, max_leaf_nodes=45, min_samples_leaf=15, random_state=SEED,
        )
        oof_q_nh[:, j] = cross_val_predict(
            mn, X_ext.loc[nonhr_mask, NONHR_REG_FEATURES], yr_tr[nonhr_mask], cv=reg_kf, n_jobs=1
        )
        mn.fit(X_ext.loc[nonhr_mask, NONHR_REG_FEATURES], yr_tr[nonhr_mask])
        q_nh_models[q] = mn

        if fit_quantiles:
            mh = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, learning_rate=0.05,
                max_iter=q_iter_hr, max_leaf_nodes=45, min_samples_leaf=15, random_state=SEED,
            )
            oof_q_hr[:, j] = cross_val_predict(
                mh, X_ext.loc[hr_mask, HR_REG_FEATURES], yr_tr[hr_mask], cv=reg_kf, n_jobs=1
            )
            mh.fit(X_ext.loc[hr_mask, HR_REG_FEATURES], yr_tr[hr_mask])
            q_hr_models[q] = mh

    # 3. 3-class non-HR classifier stacked with OOF reg_nonhr & quantile threshold probs
    X_nh_tr = build_nonhr_clf_features(X_ext.loc[nonhr_mask], oof_rem_nh, oof_q_nh, levels)
    yc_nh = yc_tr[nonhr_mask]
    cv_nh = StratifiedKFold(cv_folds, shuffle=True, random_state=SEED)
    nonhr_hgb, nonhr_mlp = _make_nonhr_clf_estimators(quick)
    oof_nh_h = cross_val_predict(
        nonhr_hgb, X_nh_tr[NONHR_CLF_HGB_FEATURES], yc_nh, cv=cv_nh, method="predict_proba", n_jobs=1
    )
    oof_nh_m = cross_val_predict(
        nonhr_mlp, X_nh_tr[NONHR_CLF_MLP_FEATURES], yc_nh, cv=cv_nh, method="predict_proba", n_jobs=-1
    )
    meta_nh = np.hstack([probs_to_logp(oof_nh_h), probs_to_logp(oof_nh_m)])
    nonhr_cal = LogisticRegression(C=1.0, max_iter=1000)
    nonhr_cal.fit(meta_nh, yc_nh)
    nonhr_hgb.fit(X_nh_tr[NONHR_CLF_HGB_FEATURES], yc_nh)
    nonhr_mlp.fit(X_nh_tr[NONHR_CLF_MLP_FEATURES], yc_nh)

    # 4. Mixture split-conformal P10/P90 calibration on strictly out-of-fold predictions
    conformal_delta = 0.0
    if fit_quantiles:
        oof_q_hr_all = np.column_stack([q_hr_models[q].predict(X_ext[HR_REG_FEATURES]) for q in levels])
        oof_q_hr_all[hr_mask] = oof_q_hr
        oof_q_nh_all = np.column_stack([q_nh_models[q].predict(X_ext[NONHR_REG_FEATURES]) for q in levels])
        oof_q_nh_all[nonhr_mask] = oof_q_nh
        oof_mix_p10, oof_mix_p90 = compute_mixture_quantiles(oof_p_hr, oof_q_hr_all, oof_q_nh_all, levels)

        oof_rem_hr_all = np.clip(reg_hr.predict(X_ext[HR_REG_FEATURES]), 0.0, 1.0)
        oof_rem_hr_all[hr_mask] = np.clip(oof_rem_hr, 0.0, 1.0)
        oof_rem_nh_all = np.clip(reg_nonhr.predict(X_ext[NONHR_REG_FEATURES]), 0.0, 1.0)
        oof_rem_nh_all[nonhr_mask] = np.clip(oof_rem_nh, 0.0, 1.0)
        oof_rem_cond = np.where(oof_p_hr >= 0.5, oof_rem_hr_all, oof_rem_nh_all)

        scores = np.maximum(
            np.minimum(oof_mix_p10, oof_rem_cond) - yr_tr,
            yr_tr - np.maximum(oof_mix_p90, oof_rem_cond),
        )
        n_cal = len(scores)
        q_level = min(float(np.ceil((n_cal + 1) * 0.80) / n_cal), 1.0)
        conformal_delta = float(np.quantile(scores, q_level))

    components = {
        "hr_hgb": hr_hgb,
        "hr_mlp": hr_mlp,
        "hr_cal": hr_cal,
        "reg_hr": reg_hr,
        "reg_nonhr": reg_nonhr,
        "q_hr": q_hr_models,
        "q_nonhr": q_nh_models,
        "quantile_levels": levels,
        "nonhr_hgb": nonhr_hgb,
        "nonhr_mlp": nonhr_mlp,
        "nonhr_cal": nonhr_cal,
        "conformal_delta": conformal_delta,
    }
    diagnostics = {
        "hr_oof_log_loss": float(log_loss(y_hr, oof_p_hr)),
        "hr_calibration_weights": [float(w) for w in hr_cal.coef_.ravel()],
        "conformal_delta": conformal_delta,
    }
    return components, diagnostics


def _evaluate_hierarchical_cv(
    X_tr: pd.DataFrame, yc_tr: np.ndarray, yr_tr: np.ndarray, cv: StratifiedKFold, quick: bool
) -> tuple[dict[str, float], dict[str, float]]:
    """Run honest 5-fold CV for the hierarchical classifier and regime-conditional regressor."""
    f1_scores: list[float] = []
    r2_scores: list[float] = []
    for fold_i, (tr_idx, va_idx) in enumerate(cv.split(X_tr, yc_tr), start=1):
        comps, _ = _fit_hierarchical_core(
            X_tr.iloc[tr_idx], yc_tr[tr_idx], yr_tr[tr_idx],
            quick=True, cv_folds=3, fit_quantiles=False,
        )
        fold_bundle = {"architecture": "hierarchical_regime_conditional", "components": comps}
        levels = comps["quantile_levels"]
        for q in levels:
            if q not in comps["q_nonhr"]:
                comps["q_nonhr"][q] = comps["q_nonhr"][0.50]
        pred_out = predict_bundle(fold_bundle, X_tr.iloc[va_idx], include_quantiles=False)
        fold_f1 = float(f1_score(yc_tr[va_idx], pred_out["pred_idx"], average="macro"))
        fold_r2 = float(r2_score(yr_tr[va_idx], pred_out["remnant"]))
        f1_scores.append(fold_f1)
        r2_scores.append(fold_r2)
        print(f"    [CV fold {fold_i}/5] macro-F1={fold_f1:.4f} | R2={fold_r2:.4f}", flush=True)
    return (
        {"mean": float(np.mean(f1_scores)), "std": float(np.std(f1_scores))},
        {"mean": float(np.mean(r2_scores)), "std": float(np.std(r2_scores))},
    )


def _compute_mc_bayes_benchmark(df_te: pd.DataFrame, yc_te: np.ndarray, yr_te: np.ndarray, n_mc: int) -> dict:
    """Compute Monte Carlo Bayes optimal reference on the held-out test split."""
    rng = np.random.default_rng(SEED)
    n_te = len(df_te)
    bayes_probs = np.zeros((n_te, len(CLASSES)), dtype=float)
    bayes_rem = np.zeros(n_te, dtype=float)
    bayes_p10 = np.zeros(n_te, dtype=float)
    bayes_p90 = np.zeros(n_te, dtype=float)

    for start in range(0, n_te, 500):
        end = min(start + 500, n_te)
        k = end - start
        chunk = df_te.iloc[start:end]
        m_t = np.repeat(chunk["target_mass_me"].to_numpy()[:, None], n_mc, axis=1)
        gam = np.repeat(chunk["mass_ratio"].to_numpy()[:, None], n_mc, axis=1)
        rt = np.repeat(chunk["target_density"].to_numpy()[:, None], n_mc, axis=1)
        rp = np.repeat(chunk["projectile_density"].to_numpy()[:, None], n_mc, axis=1)
        vk = np.repeat(chunk["impact_velocity_kms"].to_numpy()[:, None], n_mc, axis=1)
        th = np.repeat(chunk["impact_angle_deg"].to_numpy()[:, None], n_mc, axis=1)

        c_star = C_STAR_NOMINAL * rng.lognormal(0.0, 0.15, (k, n_mc))
        hr_v = rng.normal(HR_VELOCITY_NOMINAL, 0.15, (k, n_mc))
        f_noise = rng.normal(0.0, 0.025, (k, n_mc))

        q = collision_quantities(m_t, gam, rt, rp, vk, th, c_star=c_star)
        lbl, frac = outcome(q, hr_velocity=hr_v, frac_noise=f_noise)
        for c in range(len(CLASSES)):
            bayes_probs[start:end, c] = np.mean(lbl == c, axis=1)
        bayes_rem[start:end] = np.mean(frac, axis=1)
        bayes_p10[start:end] = np.quantile(frac, 0.10, axis=1)
        bayes_p90[start:end] = np.quantile(frac, 0.90, axis=1)

    bayes_pred = np.argmax(bayes_probs, axis=1)
    return {
        "mc_samples": int(n_mc),
        "accuracy": float(accuracy_score(yc_te, bayes_pred)),
        "macro_f1": float(f1_score(yc_te, bayes_pred, average="macro")),
        "log_loss": float(log_loss(yc_te, np.clip(bayes_probs, 1e-15, 1.0))),
        "r2": float(r2_score(yr_te, bayes_rem)),
        "mae": float(mean_absolute_error(yr_te, bayes_rem)),
        "coverage_80": float(np.mean((yr_te >= bayes_p10) & (yr_te <= bayes_p90))),
        "bayes_pred": bayes_pred,
        "bayes_p10": bayes_p10,
        "bayes_p90": bayes_p90,
    }


def _evaluate_ood_stability(bundle: dict) -> dict:
    """Validate stability across OOD velocities up to 150 km/s (v/v_esc > 10) and near b_crit."""
    rows = []
    for m_t in (0.0005, 0.0022, 0.1, 1.0, 5.0, 10.0):
        for gam in (0.01, 0.05, 0.2, 0.5, 0.9):
            q0 = collision_quantities(m_t, gam, 5000.0, 5000.0, 1.0, 0.0)
            bc = float(q0["b_crit"])
            for db in (-0.001, 0.001):
                b = float(np.clip(bc + db, 0.0, 0.999))
                theta = float(np.degrees(np.arcsin(b)))
                for v in (20.0, 80.0, 150.0):
                    rows.append({
                        "target_mass_me": m_t,
                        "mass_ratio": gam,
                        "target_density": 5000.0,
                        "projectile_density": 5000.0,
                        "impact_velocity_kms": v,
                        "impact_angle_deg": theta,
                    })
    ood_df = pd.DataFrame(rows)
    X_ood = build_features(ood_df)
    out = predict_bundle(bundle, X_ood)
    q_ood = collision_quantities(
        ood_df["target_mass_me"], ood_df["mass_ratio"],
        ood_df["target_density"], ood_df["projectile_density"],
        ood_df["impact_velocity_kms"], ood_df["impact_angle_deg"],
    )
    ref_cls, ref_frac = outcome(q_ood)
    errs = np.abs(out["remnant"] - ref_frac)
    return {
        "n_samples": int(len(ood_df)),
        "accuracy": float(accuracy_score(ref_cls, out["pred_idx"])),
        "max_abs_error": float(np.max(errs)),
        "mae": float(np.mean(errs)),
        "max_v_kms": float(ood_df["impact_velocity_kms"].max()),
        "max_v_over_vesc": float(X_ood["velocity_over_escape"].max()),
    }


def main(n: int, quick: bool) -> None:
    t0 = time.time()
    df = load_data(n)
    y_cls = df["outcome"].to_numpy()
    y_reg = df["largest_remnant_fraction"].to_numpy()
    X = build_features(df)

    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te, _, df_te = train_test_split(
        X, y_cls, y_reg, df, test_size=0.2, stratify=y_cls, random_state=SEED
    )
    print(f"Train {len(X_tr):,} | Test {len(X_te):,} | Base Features {X.shape[1]}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    reg_cv = KFold(5, shuffle=True, random_state=SEED)

    # ---- 1. 5-fold CV classifier comparison ----------------------------------
    print("\n[1/5] Cross-validated classifier comparison (macro-F1, 5-fold)")
    clf_baselines = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=120 if quick else 200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting (unconditional)": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200 if quick else 300, max_leaf_nodes=31, random_state=SEED
        ),
    }
    cv_results: dict[str, dict[str, float]] = {}
    for name, est in clf_baselines.items():
        scores = cross_val_score(est, X_tr, yc_tr, cv=cv, scoring="f1_macro", n_jobs=1)
        cv_results[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
        print(f"  {name:44s} {scores.mean():.4f} +/- {scores.std():.4f}")

    hier_name = "Hierarchical Regime-Conditional (HGB+MLP)"
    hier_cls_cv, hier_reg_cv = _evaluate_hierarchical_cv(X_tr, yc_tr, yr_tr, cv, quick)
    cv_results[hier_name] = hier_cls_cv
    print(f"  {hier_name:44s} {hier_cls_cv['mean']:.4f} +/- {hier_cls_cv['std']:.4f}")
    best_name = max(cv_results, key=lambda k: cv_results[k]["mean"])
    print(f"  -> selected: {best_name}")

    # ---- 2. 5-fold CV regressor comparison -----------------------------------
    print("\n[2/5] Regressor model comparison (5-fold CV R2)")
    reg_baselines = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge()),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100 if quick else 160, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=250 if quick else 350, max_leaf_nodes=31, random_state=SEED
        ),
    }
    reg_cv_results: dict[str, dict[str, float]] = {}
    for name, est in reg_baselines.items():
        r_scores = cross_val_score(est, X_tr, yr_tr, cv=reg_cv, scoring="r2", n_jobs=1)
        reg_cv_results[name] = {"mean": float(r_scores.mean()), "std": float(r_scores.std())}
        print(f"  {name:44s} {r_scores.mean():.4f} +/- {r_scores.std():.4f}")

    best_reg_name = "Regime-Conditional (HR + Non-HR)"
    reg_cv_results[best_reg_name] = hier_reg_cv
    print(f"  {best_reg_name:44s} {hier_reg_cv['mean']:.4f} +/- {hier_reg_cv['std']:.4f}")

    # ---- 3. Train final hierarchical bundle + mixture conformal calibration ---
    print("\n[3/5] Training final hierarchical bundle & mixture conformal quantiles")
    components, diag = _fit_hierarchical_core(X_tr, yc_tr, yr_tr, quick=quick, cv_folds=5, fit_quantiles=True)
    clf_wrapper = HierarchicalCollisionClassifier(components)
    reg_wrapper = RegimeConditionalRegressor(components)

    bundle = {
        "architecture": "hierarchical_regime_conditional",
        "classifier": clf_wrapper,
        "regressor": reg_wrapper,
        "components": components,
        "features": ALL_FEATURES,
        "classes": CLASSES,
        "selected_model": hier_name,
        "selected_regressor": best_reg_name,
    }

    # ---- 4. Held-out test evaluation, MC Bayes benchmark, OOD & ablation ------
    print("\n[4/5] Evaluating on held-out test split, 2,048-MC Bayes & OOD suite")
    out = predict_bundle(bundle, X_te)
    pred = out["pred_idx"]
    raw_pred = out["raw_idx"]
    proba = out["proba"]
    rp, rp10, rp90 = out["remnant"], out["p10"], out["p90"]

    raw_disagree = boundary_disagreement_rate(raw_pred, out["remnant_nonhr"])
    final_disagree = boundary_disagreement_rate(pred, rp)
    coverage_80 = float(np.mean((yr_te >= rp10) & (yr_te <= rp90)))
    mean_width = float(np.mean(rp90 - rp10))

    hr_trans = (
        (X_te["b_over_bcrit"].to_numpy() > 1.0)
        & (X_te["velocity_over_escape"].to_numpy() >= 1.15)
        & (X_te["velocity_over_escape"].to_numpy() <= 1.65)
    )
    hr_trans_cov = float(np.mean((yr_te[hr_trans] >= rp10[hr_trans]) & (yr_te[hr_trans] <= rp90[hr_trans])))
    yr_zero_mean = float(np.mean(rp[yr_te == 0.0]))
    max_abs_err = float(np.max(np.abs(yr_te - rp)))

    n_mc = 512 if quick else 2048
    bayes = _compute_mc_bayes_benchmark(df_te, yc_te, yr_te, n_mc=n_mc)
    bayes_hr_acc = float(accuracy_score(yc_te[hr_trans], bayes["bayes_pred"][hr_trans]))
    bayes_hr_cov = float(
        np.mean((yr_te[hr_trans] >= bayes["bayes_p10"][hr_trans]) & (yr_te[hr_trans] <= bayes["bayes_p90"][hr_trans]))
    )

    cm = confusion_matrix(yc_te, pred)
    report = classification_report(yc_te, pred, target_names=CLASSES, output_dict=True)
    cls_metrics = {
        "accuracy": float(accuracy_score(yc_te, pred)),
        "macro_f1": float(f1_score(yc_te, pred, average="macro")),
        "raw_accuracy": float(accuracy_score(yc_te, raw_pred)),
        "raw_macro_f1": float(f1_score(yc_te, raw_pred, average="macro")),
        "raw_disagreement_rate": raw_disagree,
        "reconciled_disagreement_rate": final_disagree,
        "log_loss": float(log_loss(yc_te, proba)),
        "per_class": {
            c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
            for c in CLASSES
        },
    }
    reg_metrics = {
        "r2": float(r2_score(yr_te, rp)),
        "mae": float(mean_absolute_error(yr_te, rp)),
        "rmse": float(np.sqrt(np.mean((yr_te - rp) ** 2))),
        "interval_coverage_80": coverage_80,
        "hr_trans_coverage_80": hr_trans_cov,
        "mean_interval_width": mean_width,
        "yr_zero_mean_pred": yr_zero_mean,
        "max_abs_error": max_abs_err,
        "conformal_delta": diag["conformal_delta"],
    }

    print(
        f"  Model : acc {cls_metrics['accuracy']:.5f} (raw {cls_metrics['raw_accuracy']:.5f}) "
        f"| macro-F1 {cls_metrics['macro_f1']:.5f} | log-loss {cls_metrics['log_loss']:.5f}"
    )
    print(
        f"  Bayes : acc {bayes['accuracy']:.5f} | macro-F1 {bayes['macro_f1']:.5f} "
        f"| log-loss {bayes['log_loss']:.5f} ({n_mc} MC)"
    )
    print(
        f"  HR_tr : acc {accuracy_score(yc_te[hr_trans], pred[hr_trans]):.4f} "
        f"(Bayes {bayes_hr_acc:.4f}) | cov {hr_trans_cov * 100:.1f}%"
    )
    print(
        f"  Reg   : R2 {reg_metrics['r2']:.5f} | MAE {reg_metrics['mae']:.5f} "
        f"| cov {coverage_80 * 100:.1f}% (width {mean_width:.3f}) | yr==0 mean {yr_zero_mean:.4f}"
    )

    # Preset 5 check
    p5_df = pd.DataFrame([{
        "target_mass_me": 0.0022,
        "mass_ratio": 0.12,
        "target_density": 1900.0,
        "projectile_density": 1700.0,
        "impact_velocity_kms": 1.5,
        "impact_angle_deg": 45.0,
    }])
    p5_out = predict_bundle(bundle, build_features(p5_df))
    p5_idx = int(p5_out["pred_idx"][0])
    preset5_info = {
        "prediction": CLASSES[p5_idx],
        "confidence": float(p5_out["proba"][0, p5_idx]),
        "probabilities": {CLASSES[i]: float(p5_out["proba"][0, i]) for i in range(len(CLASSES))},
        "remnant": float(p5_out["remnant"][0]),
        "p10": float(p5_out["p10"][0]),
        "p90": float(p5_out["p90"][0]),
    }
    print(
        f"  Preset5: {preset5_info['prediction']} ({preset5_info['confidence'] * 100:.2f}%), "
        f"rem={preset5_info['remnant']:.4f}"
    )

    ood_info = _evaluate_ood_stability(bundle)
    print(
        f"  OOD   : N={ood_info['n_samples']} acc={ood_info['accuracy']:.4f}, "
        f"max_err={ood_info['max_abs_error']:.4f}, mae={ood_info['mae']:.4f}"
    )

    # Ablation: raw 6 inputs only
    raw_clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200 if quick else 300, max_leaf_nodes=31, random_state=SEED
    )
    raw_clf.fit(X_tr[RAW_FEATURES], yc_tr)
    raw_only_pred = raw_clf.predict(X_te[RAW_FEATURES])
    ablation = {
        "raw_only_accuracy": float(accuracy_score(yc_te, raw_only_pred)),
        "raw_only_macro_f1": float(f1_score(yc_te, raw_only_pred, average="macro")),
    }
    print(
        f"  Ablation (raw 6 only): acc {ablation['raw_only_accuracy']:.4f} "
        f"| macro-F1 {ablation['raw_only_macro_f1']:.4f}"
    )

    # ---- 5. Plots + save -----------------------------------------------------
    print("\n[5/5] Plots and saving")
    visual = _compute_eval_visual_vectors(bundle, X_te, yc_tr, yc_te, yr_te, rp, rp10, rp90)
    plots = ROOT / "static" / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, plots / "confusion_matrix.png")
    plot_regression(yr_te, rp, rp10, rp90, plots / "remnant_regression.png")
    plot_distribution(np.asarray(visual["train_class_counts"]), plots / "class_distribution.png")
    plot_importance(
        ALL_FEATURES,
        np.asarray(visual["imp_means"]),
        np.asarray(visual["imp_stds"]),
        plots / "feature_importance.png",
    )

    y_hr_te = (yc_te == 3).astype(int)
    p_hr_te = out["p_hr"]
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = {
        "trained_at": trained_at,
        "dataset": {
            "rows": int(len(df)),
            "train": int(len(X_tr)),
            "test": int(len(X_te)),
            "features": ALL_FEATURES,
            "class_balance": {CLASSES[i]: float(np.mean(y_cls == i)) for i in range(4)},
            "train_class_counts": visual["train_class_counts"],
            "test_class_counts": visual["test_class_counts"],
        },
        "model_selection": cv_results,
        "regressor_selection": reg_cv_results,
        "selected_model": hier_name,
        "selected_regressor": best_reg_name,
        "best_hyperparameters": {
            "architecture": "hierarchical_regime_conditional",
            "hr_detector": "HGB(leaf=30,nodes=7,mono) + MLP(32,16,alpha=0.05) + logit_cal",
            "nonhr_classifier": "HGB(leaf=30,nodes=15) + MLP(32,16,alpha=0.05) + quantile_probs",
            "regressors": "L1 HistGradientBoosting (HR + Non-HR conditional)",
            "conformal_delta": diag["conformal_delta"],
        },
        "classification": cls_metrics,
        "confusion_matrix": cm.tolist(),
        "regression": reg_metrics,
        "hr_detector": {
            "oof_log_loss": diag["hr_oof_log_loss"],
            "test_log_loss": float(log_loss(y_hr_te, np.clip(p_hr_te, 1e-6, 1.0 - 1e-6))),
            "test_accuracy": float(accuracy_score(y_hr_te, p_hr_te >= 0.5)),
            "calibration_weights": diag["hr_calibration_weights"],
        },
        "hr_transition_zone": {
            "n_samples": int(hr_trans.sum()),
            "raw_accuracy": float(accuracy_score(yc_te[hr_trans], raw_pred[hr_trans])),
            "accuracy": float(accuracy_score(yc_te[hr_trans], pred[hr_trans])),
            "coverage_80": hr_trans_cov,
            "bayes_accuracy": bayes_hr_acc,
            "bayes_coverage_80": bayes_hr_cov,
        },
        "bayes_benchmark": {
            k: v for k, v in bayes.items()
            if k not in ("bayes_pred", "bayes_p10", "bayes_p90")
        },
        "ood_validation": ood_info,
        "preset_5": preset5_info,
        "ablation": ablation,
        "top_features": [
            {"feature": d["feature"], "importance": d["mean"]}
            for d in visual["feature_importances"][:6]
        ],
        "feature_importances": visual["feature_importances"],
        "regression_scatter": visual["regression_scatter"],
    }

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    (models / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    bundle["trained_at"] = trained_at
    joblib.dump(bundle, models / "collision_model.joblib", compress=3)
    print(f"Saved models/ and static/plots/  ({time.time() - t0:.0f}s total)")


def _compute_eval_visual_vectors(
    bundle: dict,
    X_te: pd.DataFrame,
    yc_tr: np.ndarray,
    yc_te: np.ndarray,
    yr_te: np.ndarray,
    rp: np.ndarray,
    rp10: np.ndarray,
    rp90: np.ndarray,
) -> dict:
    """Compute exact interactive chart series (14 importances, class counts, stratified scatter)."""
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(X_te), size=min(2500, len(X_te)), replace=False)
    e2e = _EndToEndClassifier(bundle)
    imp = permutation_importance(
        e2e, X_te.iloc[sample], yc_te[sample],
        n_repeats=5, scoring="f1_macro", random_state=SEED, n_jobs=1,
    )
    feature_importances = sorted(
        (
            {"feature": f, "mean": float(m), "std": float(s)}
            for f, m, s in zip(ALL_FEATURES, imp.importances_mean, imp.importances_std)
        ),
        key=lambda d: -d["mean"],
    )

    n_scatter = min(1200, len(X_te))
    _, s_idx = train_test_split(
        np.arange(len(X_te)), test_size=n_scatter, stratify=yc_te, random_state=SEED
    )
    s_idx = s_idx[np.argsort(yr_te[s_idx], kind="stable")]
    band_idx = np.unique(np.round(np.linspace(0, len(s_idx) - 1, min(240, len(s_idx)))).astype(int))

    return {
        "train_class_counts": [int(c) for c in np.bincount(yc_tr, minlength=4)],
        "test_class_counts": [int(c) for c in np.bincount(yc_te, minlength=4)],
        "imp_means": [float(m) for m in imp.importances_mean],
        "imp_stds": [float(s) for s in imp.importances_std],
        "feature_importances": feature_importances,
        "regression_scatter": {
            "n_total_test": int(len(yr_te)),
            "n_sample": int(len(s_idx)),
            "y_true": [round(float(v), 4) for v in yr_te[s_idx]],
            "y_pred": [round(float(v), 4) for v in rp[s_idx]],
            "p10": [round(float(v), 4) for v in rp10[s_idx]],
            "p90": [round(float(v), 4) for v in rp90[s_idx]],
            "true_cls": [int(c) for c in yc_te[s_idx]],
            "band_indices": [int(i) for i in band_idx],
        },
    }


def export_eval_only() -> None:
    """Populate interactive evaluation chart vectors into models/metrics.json without retraining."""
    data_path = ROOT / "data" / "collisions.csv"
    model_path = ROOT / "models" / "collision_model.joblib"
    metrics_path = ROOT / "models" / "metrics.json"
    if not data_path.exists() or not model_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("data/collisions.csv, models/collision_model.joblib, and models/metrics.json must exist")

    df = pd.read_csv(data_path)
    y_cls = df["outcome"].to_numpy()
    y_reg = df["largest_remnant_fraction"].to_numpy()
    X = build_features(df)
    _, X_te, yc_tr, yc_te, _, yr_te = train_test_split(
        X, y_cls, y_reg, test_size=0.2, stratify=y_cls, random_state=SEED
    )

    bundle = joblib.load(model_path)
    out = predict_bundle(bundle, X_te, include_quantiles=True)
    visual = _compute_eval_visual_vectors(
        bundle, X_te, yc_tr, yc_te, yr_te, out["remnant"], out["p10"], out["p90"]
    )

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["dataset"]["train_class_counts"] = visual["train_class_counts"]
    metrics["dataset"]["test_class_counts"] = visual["test_class_counts"]
    metrics["top_features"] = [
        {"feature": d["feature"], "importance": d["mean"]}
        for d in visual["feature_importances"][:6]
    ]
    metrics["feature_importances"] = visual["feature_importances"]
    metrics["regression_scatter"] = visual["regression_scatter"]
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"Exported eval vectors to metrics.json: {len(visual['feature_importances'])} features, "
        f"{visual['regression_scatter']['n_sample']} scatter pts, train counts {visual['train_class_counts']}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000, help="rows if dataset must be generated")
    ap.add_argument("--quick", action="store_true", help="smaller search for a fast run")
    ap.add_argument("--export-eval-only", action="store_true", help="update interactive plot vectors in metrics.json without retraining")
    args = ap.parse_args()
    if args.export_eval_only:
        export_eval_only()
    else:
        main(args.n, args.quick)
