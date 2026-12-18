"""Read-only Before (git HEAD) vs After ML & Physics/Animation Audit Harness.

Compares the baseline model in ``HEAD:models/collision_model.joblib`` against the
upgraded hierarchical model in ``models/collision_model.joblib`` across:
1. Exact held-out 8,000-row stratified test split (overall & per-class precision,
   recall, F1, one-vs-rest accuracy, ECE, Brier, log-loss, R2, MAE, RMSE,
   80% conformal coverage, non-HR contradiction rate, McNemar test, and 2,000-iter
   paired bootstrap 95% confidence intervals).
2. All 12 domain/physics slices plus composition bands and 5 UI presets (with
   20,000-MC Bayes truth).
3. Out-of-distribution probes: knife-edge b_crit transition, untrained density
   gaps, OOD Super-Earth masses (5-10 M_earth), and OOD hypervelocities (to 150 km/s).
4. Quantitative audit of ``src/physics.py`` / ``data/collisions.csv`` anomalies
   without mutating any data, models, or git state.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import ALL_FEATURES, build_features, predict_bundle  # noqa: E402
from physics import (  # noqa: E402
    CLASSES,
    C_STAR_NOMINAL,
    HR_VELOCITY_NOMINAL,
    M_EARTH,
    R_EARTH,
    body_radius,
    collision_quantities,
    outcome,
)
from train import SEED  # noqa: E402

DATA_PATH = ROOT / "data" / "collisions.csv"
AFTER_MODEL_PATH = ROOT / "models" / "collision_model.joblib"
EXPECTED_CSV_SHA256 = "5E1D538C20E07A71F716919FCD38BF76798218EDFF717154BBFBC7BF194F2352"

PRESETS = [
    ("Preset 01: Moon-forming giant impact", [0.9, 0.12, 5200.0, 4500.0, 10.0, 45.0]),
    ("Preset 02: Gentle accretion", [1.0, 0.05, 3500.0, 3500.0, 12.0, 30.0]),
    ("Preset 03: Grazing hit-and-run", [0.8, 0.3, 5000.0, 5000.0, 14.0, 58.0]),
    ("Preset 04: Head-on catastrophe", [0.5, 0.8, 3000.0, 3000.0, 30.0, 5.0]),
    ("Preset 05: Icy dwarf-planet impact", [0.0022, 0.12, 1900.0, 1700.0, 1.5, 45.0]),
]

RAW_COLS = [
    "target_mass_me",
    "mass_ratio",
    "target_density",
    "projectile_density",
    "impact_velocity_kms",
    "impact_angle_deg",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _load_before_bundle() -> tuple[dict, int, float]:
    raw_bytes = subprocess.check_output(
        ["git", "show", "HEAD:models/collision_model.joblib"], cwd=str(ROOT)
    )
    t0 = time.perf_counter()
    bundle = joblib.load(io.BytesIO(raw_bytes))
    load_ms = (time.perf_counter() - t0) * 1000.0
    return bundle, len(raw_bytes), load_ms


def _load_after_bundle() -> tuple[dict, int, float]:
    size_bytes = AFTER_MODEL_PATH.stat().st_size
    t0 = time.perf_counter()
    bundle = joblib.load(AFTER_MODEL_PATH)
    load_ms = (time.perf_counter() - t0) * 1000.0
    return bundle, size_bytes, load_ms


def _predict_before(bundle: dict, X: pd.DataFrame) -> dict[str, np.ndarray]:
    Xf = X[bundle["features"]]
    proba = np.clip(bundle["classifier"].predict_proba(Xf), 0.0, 1.0)
    pred_idx = np.argmax(proba, axis=1).astype(int)
    rem = np.clip(bundle["regressor"].predict(Xf), 0.0, 1.0)
    return {
        "pred_idx": pred_idx,
        "raw_idx": pred_idx,
        "proba": proba,
        "remnant": rem,
    }


def _non_hr_contradiction_stats(pred_idx: np.ndarray, rem: np.ndarray) -> tuple[int, float]:
    """Count predictions in {0,1,2} whose class threshold contradicts remnant fraction."""
    exp_cls = np.where(rem >= 0.95, 0, np.where(rem >= 0.5, 1, 2))
    mask = (pred_idx != 3) & (pred_idx != exp_cls)
    count = int(np.sum(mask))
    return count, (count / len(pred_idx) * 100.0) if len(pred_idx) else 0.0


def _ece_and_brier(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> tuple[float, float, float, int]:
    """Compute 10-bin Expected Calibration Error, multi-class Brier, and >=0.90 error."""
    proba_safe = np.clip(proba, 1e-15, 1.0)
    row_sums = proba_safe.sum(axis=1, keepdims=True)
    proba_safe = proba_safe / np.where(row_sums > 0, row_sums, 1.0)

    y_onehot = np.eye(len(CLASSES), dtype=float)[y_true]
    brier = float(np.mean(np.sum((proba_safe - y_onehot) ** 2, axis=1)))

    conf = np.max(proba_safe, axis=1)
    pred = np.argmax(proba_safe, axis=1)
    correct = (pred == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (conf >= edges[b]) & (conf <= edges[b + 1])
        else:
            mask = (conf >= edges[b]) & (conf < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    hi_mask = conf >= 0.90
    hi_cnt = int(np.sum(hi_mask))
    hi_err = float((1.0 - np.mean(correct[hi_mask])) * 100.0) if hi_cnt > 0 else 0.0
    return float(ece), brier, hi_err, hi_cnt


def _evaluate_predictions(
    y_cls: np.ndarray,
    y_reg: np.ndarray,
    pred_idx: np.ndarray,
    proba: np.ndarray,
    rem: np.ndarray,
    p10: np.ndarray | None = None,
    p90: np.ndarray | None = None,
) -> dict:
    n = len(y_cls)
    acc = float(accuracy_score(y_cls, pred_idx) * 100.0)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_cls, pred_idx, labels=[0, 1, 2, 3], average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_cls, pred_idx, labels=[0, 1, 2, 3], average="weighted", zero_division=0
    )
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_cls, pred_idx, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    ll = float(log_loss(y_cls, np.clip(proba, 1e-15, 1.0), labels=[0, 1, 2, 3]))
    ece, brier, hi_conf_err, hi_conf_n = _ece_and_brier(y_cls, proba)
    cm = confusion_matrix(y_cls, pred_idx, labels=[0, 1, 2, 3])

    per_class = {}
    for c_idx, cname in enumerate(CLASSES):
        ovr_acc = float(np.mean((pred_idx == c_idx) == (y_cls == c_idx)) * 100.0)
        per_class[cname] = {
            "precision_pct": float(prec_c[c_idx] * 100.0),
            "recall_pct": float(rec_c[c_idx] * 100.0),
            "f1_pct": float(f1_c[c_idx] * 100.0),
            "ovr_accuracy_pct": ovr_acc,
            "support": int(sup_c[c_idx]),
            "predicted_count": int(np.sum(pred_idx == c_idx)),
        }

    abs_err = np.abs(y_reg - rem)
    r2 = float(r2_score(y_reg, rem))
    mae = float(mean_absolute_error(y_reg, rem))
    rmse = float(root_mean_squared_error(y_reg, rem))
    p95_err = float(np.percentile(abs_err, 95))
    max_err = float(np.max(abs_err))
    contra_n, contra_pct = _non_hr_contradiction_stats(pred_idx, rem)

    cov80 = None
    width80 = None
    hr_trans_cov80 = None
    if p10 is not None and p90 is not None:
        cov80 = float(np.mean((y_reg >= p10) & (y_reg <= p90)) * 100.0)
        width80 = float(np.mean(p90 - p10) * 100.0)

    return {
        "n": int(n),
        "accuracy_pct": acc,
        "macro_precision_pct": float(prec_m * 100.0),
        "macro_recall_pct": float(rec_m * 100.0),
        "macro_f1_pct": float(f1_m * 100.0),
        "weighted_precision_pct": float(prec_w * 100.0),
        "weighted_recall_pct": float(rec_w * 100.0),
        "weighted_f1_pct": float(f1_w * 100.0),
        "log_loss": ll,
        "ece": ece,
        "brier": brier,
        "high_conf_error_pct": hi_conf_err,
        "high_conf_count": hi_conf_n,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "r2": r2,
        "mae": mae,
        "mae_pct_pts": mae * 100.0,
        "rmse": rmse,
        "p95_abs_err": p95_err,
        "max_abs_err": max_err,
        "non_hr_contradiction_count": contra_n,
        "non_hr_contradiction_pct": contra_pct,
        "coverage_80_pct": cov80,
        "mean_width_80_pct_pts": width80,
        "hr_trans_coverage_80_pct": hr_trans_cov80,
    }


def _bootstrap_paired_cis(
    y_cls: np.ndarray,
    y_reg: np.ndarray,
    b_pred: np.ndarray,
    b_proba: np.ndarray,
    b_rem: np.ndarray,
    a_pred: np.ndarray,
    a_proba: np.ndarray,
    a_rem: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    """Paired bootstrap 95% CIs for After minus Before deltas plus McNemar test."""
    rng = np.random.default_rng(seed)
    n = len(y_cls)

    b_correct = (b_pred == y_cls).astype(float)
    a_correct = (a_pred == y_cls).astype(float)
    b_ll = -np.log(np.clip(b_proba[np.arange(n), y_cls], 1e-15, 1.0))
    a_ll = -np.log(np.clip(a_proba[np.arange(n), y_cls], 1e-15, 1.0))
    b_ae = np.abs(y_reg - b_rem)
    a_ae = np.abs(y_reg - a_rem)

    b_pair_code = y_cls * 4 + b_pred
    a_pair_code = y_cls * 4 + a_pred

    d_acc = np.empty(n_boot, dtype=float)
    d_mf1 = np.empty(n_boot, dtype=float)
    d_ll = np.empty(n_boot, dtype=float)
    d_mae = np.empty(n_boot, dtype=float)
    d_prec = np.empty((n_boot, 4), dtype=float)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d_acc[i] = (np.mean(a_correct[idx]) - np.mean(b_correct[idx])) * 100.0
        d_ll[i] = float(np.mean(a_ll[idx]) - np.mean(b_ll[idx]))
        d_mae[i] = float(np.mean(a_ae[idx]) - np.mean(b_ae[idx])) * 100.0

        cm_b = np.bincount(b_pair_code[idx], minlength=16).reshape(4, 4).astype(float)
        cm_a = np.bincount(a_pair_code[idx], minlength=16).reshape(4, 4).astype(float)

        tp_b = np.diag(cm_b)
        fp_b = cm_b.sum(axis=0) - tp_b
        fn_b = cm_b.sum(axis=1) - tp_b
        pb = np.divide(tp_b, tp_b + fp_b, out=np.zeros(4), where=(tp_b + fp_b) > 0)
        f1b = np.divide(2 * tp_b, 2 * tp_b + fp_b + fn_b, out=np.zeros(4), where=(2 * tp_b + fp_b + fn_b) > 0)

        tp_a = np.diag(cm_a)
        fp_a = cm_a.sum(axis=0) - tp_a
        fn_a = cm_a.sum(axis=1) - tp_a
        pa = np.divide(tp_a, tp_a + fp_a, out=np.zeros(4), where=(tp_a + fp_a) > 0)
        f1a = np.divide(2 * tp_a, 2 * tp_a + fp_a + fn_a, out=np.zeros(4), where=(2 * tp_a + fp_a + fn_a) > 0)

        d_mf1[i] = float(np.mean(f1a) - np.mean(f1b)) * 100.0
        d_prec[i] = (pa - pb) * 100.0

    def _ci(arr: np.ndarray) -> dict:
        return {
            "mean_delta": float(np.mean(arr)),
            "ci95_lo": float(np.percentile(arr, 2.5)),
            "ci95_hi": float(np.percentile(arr, 97.5)),
        }

    after_only = int(np.sum((a_pred == y_cls) & (b_pred != y_cls)))
    before_only = int(np.sum((b_pred == y_cls) & (a_pred != y_cls)))
    discordant = after_only + before_only
    mcnemar_p = float(binomtest(after_only, n=discordant, p=0.5).pvalue) if discordant > 0 else 1.0

    per_class_prec_delta = {
        cname: _ci(d_prec[:, ci]) for ci, cname in enumerate(CLASSES)
    }

    return {
        "n_bootstrap": n_boot,
        "delta_accuracy_pct_pts": _ci(d_acc),
        "delta_macro_f1_pct_pts": _ci(d_mf1),
        "delta_log_loss": _ci(d_ll),
        "delta_mae_pct_pts": _ci(d_mae),
        "delta_per_class_precision_pct_pts": per_class_prec_delta,
        "mcnemar": {
            "after_only_right": after_only,
            "before_only_right": before_only,
            "discordant_total": discordant,
            "net_gain": after_only - before_only,
            "p_value": mcnemar_p,
        },
    }


def _nominal_physics_predictions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    q = collision_quantities(
        df["target_mass_me"].to_numpy(),
        df["mass_ratio"].to_numpy(),
        df["target_density"].to_numpy(),
        df["projectile_density"].to_numpy(),
        df["impact_velocity_kms"].to_numpy(),
        df["impact_angle_deg"].to_numpy(),
        c_star=C_STAR_NOMINAL,
    )
    lbl, frac = outcome(q, hr_velocity=HR_VELOCITY_NOMINAL, frac_noise=0.0)
    return lbl.astype(int), np.clip(frac, 0.0, 1.0)


def _mc_bayes_distribution(
    df: pd.DataFrame, n_mc: int, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(df)
    probs = np.zeros((n, len(CLASSES)), dtype=float)
    rem_mean = np.zeros(n, dtype=float)
    p10 = np.zeros(n, dtype=float)
    p90 = np.zeros(n, dtype=float)

    for start in range(0, n, 500):
        end = min(start + 500, n)
        k = end - start
        ch = df.iloc[start:end]
        m_t = np.repeat(ch["target_mass_me"].to_numpy()[:, None], n_mc, axis=1)
        gam = np.repeat(ch["mass_ratio"].to_numpy()[:, None], n_mc, axis=1)
        rt = np.repeat(ch["target_density"].to_numpy()[:, None], n_mc, axis=1)
        rp = np.repeat(ch["projectile_density"].to_numpy()[:, None], n_mc, axis=1)
        vk = np.repeat(ch["impact_velocity_kms"].to_numpy()[:, None], n_mc, axis=1)
        th = np.repeat(ch["impact_angle_deg"].to_numpy()[:, None], n_mc, axis=1)

        c_star = C_STAR_NOMINAL * rng.lognormal(0.0, 0.15, (k, n_mc))
        hr_v = rng.normal(HR_VELOCITY_NOMINAL, 0.15, (k, n_mc))
        f_noise = rng.normal(0.0, 0.025, (k, n_mc))

        q = collision_quantities(m_t, gam, rt, rp, vk, th, c_star=c_star)
        lbl, frac = outcome(q, hr_velocity=hr_v, frac_noise=f_noise)
        for c in range(len(CLASSES)):
            probs[start:end, c] = np.mean(lbl == c, axis=1)
        rem_mean[start:end] = np.mean(frac, axis=1)
        p10[start:end] = np.quantile(frac, 0.10, axis=1)
        p90[start:end] = np.quantile(frac, 0.90, axis=1)
    return probs, rem_mean, p10, p90


def _slice_summary(
    name: str,
    mask: np.ndarray,
    yc: np.ndarray,
    yr: np.ndarray,
    b_res: dict,
    a_res: dict,
    nom_lbl: np.ndarray,
    bayes_pred: np.ndarray,
) -> dict:
    n = int(np.sum(mask))
    yt = yc[mask]
    yrt = yr[mask]
    bp = b_res["pred_idx"][mask]
    ap = a_res["pred_idx"][mask]
    br = b_res["remnant"][mask]
    ar = a_res["remnant"][mask]
    ap10 = a_res["p10"][mask]
    ap90 = a_res["p90"][mask]

    b_acc = float(accuracy_score(yt, bp) * 100.0)
    a_acc = float(accuracy_score(yt, ap) * 100.0)
    nom_acc = float(accuracy_score(yt, nom_lbl[mask]) * 100.0)
    bayes_acc = float(accuracy_score(yt, bayes_pred[mask]) * 100.0)

    present = sorted(set(yt.tolist()) | set(bp.tolist()) | set(ap.tolist()))
    b_mf1 = float(f1_score(yt, bp, labels=present, average="macro", zero_division=0) * 100.0)
    a_mf1 = float(f1_score(yt, ap, labels=present, average="macro", zero_division=0) * 100.0)
    bp_w, _, bf1_w, _ = precision_recall_fscore_support(
        yt, bp, labels=[0, 1, 2, 3], average="weighted", zero_division=0
    )
    ap_w, _, af1_w, _ = precision_recall_fscore_support(
        yt, ap, labels=[0, 1, 2, 3], average="weighted", zero_division=0
    )
    bp_c, _, _, bsup_c = precision_recall_fscore_support(
        yt, bp, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    ap_c, _, _, _ = precision_recall_fscore_support(
        yt, ap, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    hr_valid_b = (bsup_c[3] > 0) or (np.sum(bp == 3) > 0)
    hr_valid_a = (bsup_c[3] > 0) or (np.sum(ap == 3) > 0)
    pm_valid_b = (bsup_c[0] > 0) or (np.sum(bp == 0) > 0)
    pm_valid_a = (bsup_c[0] > 0) or (np.sum(ap == 0) > 0)

    b_mae = float(mean_absolute_error(yrt, br) * 100.0)
    a_mae = float(mean_absolute_error(yrt, ar) * 100.0)
    a_cov = float(np.mean((yrt >= ap10) & (yrt <= ap90)) * 100.0)
    after_only = int(np.sum((ap == yt) & (bp != yt)))
    before_only = int(np.sum((bp == yt) & (ap != yt)))

    return {
        "slice": name,
        "n": n,
        "pct_of_test": n / len(yc) * 100.0,
        "before_accuracy_pct": b_acc,
        "after_accuracy_pct": a_acc,
        "delta_accuracy_pct_pts": a_acc - b_acc,
        "before_weighted_precision_pct": float(bp_w * 100.0),
        "after_weighted_precision_pct": float(ap_w * 100.0),
        "before_weighted_f1_pct": float(bf1_w * 100.0),
        "after_weighted_f1_pct": float(af1_w * 100.0),
        "delta_weighted_precision_pct_pts": float((ap_w - bp_w) * 100.0),
        "before_macro_f1_pct": b_mf1,
        "after_macro_f1_pct": a_mf1,
        "nominal_accuracy_pct": nom_acc,
        "bayes_accuracy_pct": bayes_acc,
        "before_mae_pct_pts": b_mae,
        "after_mae_pct_pts": a_mae,
        "after_coverage_80_pct": a_cov,
        "after_only_wins": after_only,
        "before_only_wins": before_only,
        "before_hr_precision_pct": float(bp_c[3] * 100.0) if hr_valid_b else None,
        "after_hr_precision_pct": float(ap_c[3] * 100.0) if hr_valid_a else None,
        "before_pm_precision_pct": float(bp_c[0] * 100.0) if pm_valid_b else None,
        "after_pm_precision_pct": float(ap_c[0] * 100.0) if pm_valid_a else None,
    }


def _evaluate_probe_against_bayes(
    name: str, df_probe: pd.DataFrame, b_bundle: dict, a_bundle: dict, n_mc: int = 512
) -> dict:
    X_p = build_features(df_probe)
    b_res = _predict_before(b_bundle, X_p)
    a_res = predict_bundle(a_bundle, X_p, include_quantiles=True)
    probs_mc, rem_mc, p10_mc, p90_mc = _mc_bayes_distribution(df_probe, n_mc=n_mc, seed=SEED + 11)
    y_bayes = np.argmax(probs_mc, axis=1)

    b_acc = float(accuracy_score(y_bayes, b_res["pred_idx"]) * 100.0)
    a_acc = float(accuracy_score(y_bayes, a_res["pred_idx"]) * 100.0)
    bp_w, _, bf1_w, _ = precision_recall_fscore_support(
        y_bayes, b_res["pred_idx"], labels=[0, 1, 2, 3], average="weighted", zero_division=0
    )
    ap_w, _, af1_w, _ = precision_recall_fscore_support(
        y_bayes, a_res["pred_idx"], labels=[0, 1, 2, 3], average="weighted", zero_division=0
    )
    b_mae = float(mean_absolute_error(rem_mc, b_res["remnant"]) * 100.0)
    a_mae = float(mean_absolute_error(rem_mc, a_res["remnant"]) * 100.0)
    b_ll = float(log_loss(y_bayes, np.clip(b_res["proba"], 1e-15, 1.0), labels=[0, 1, 2, 3]))
    a_ll = float(log_loss(y_bayes, np.clip(a_res["proba"], 1e-15, 1.0), labels=[0, 1, 2, 3]))
    mean_bayes_agree_prob_b = float(np.mean(probs_mc[np.arange(len(df_probe)), b_res["pred_idx"]]) * 100.0)
    mean_bayes_agree_prob_a = float(np.mean(probs_mc[np.arange(len(df_probe)), a_res["pred_idx"]]) * 100.0)
    rem_cov_vs_mc_mean = float(
        np.mean((rem_mc >= a_res["p10"]) & (rem_mc <= a_res["p90"])) * 100.0
    )

    _, b_contra_pct = _non_hr_contradiction_stats(b_res["pred_idx"], b_res["remnant"])
    _, a_contra_pct = _non_hr_contradiction_stats(a_res["pred_idx"], a_res["remnant"])

    return {
        "probe": name,
        "n": int(len(df_probe)),
        "mc_samples": int(n_mc),
        "before_accuracy_vs_bayes_pct": b_acc,
        "after_accuracy_vs_bayes_pct": a_acc,
        "delta_accuracy_pct_pts": a_acc - b_acc,
        "before_weighted_precision_pct": float(bp_w * 100.0),
        "after_weighted_precision_pct": float(ap_w * 100.0),
        "before_weighted_f1_pct": float(bf1_w * 100.0),
        "after_weighted_f1_pct": float(af1_w * 100.0),
        "before_mae_vs_bayes_pct_pts": b_mae,
        "after_mae_vs_bayes_pct_pts": a_mae,
        "before_log_loss_vs_bayes": b_ll,
        "after_log_loss_vs_bayes": a_ll,
        "before_expected_bayes_hit_pct": mean_bayes_agree_prob_b,
        "after_expected_bayes_hit_pct": mean_bayes_agree_prob_a,
        "after_band_covers_bayes_mean_pct": rem_cov_vs_mc_mean,
        "before_contradiction_pct": b_contra_pct,
        "after_contradiction_pct": a_contra_pct,
    }


def _evaluate_presets(b_bundle: dict, a_bundle: dict) -> list[dict]:
    df_pre = pd.DataFrame([vals for _, vals in PRESETS], columns=RAW_COLS)
    X_pre = build_features(df_pre)
    b_res = _predict_before(b_bundle, X_pre)
    a_res = predict_bundle(a_bundle, X_pre, include_quantiles=True)
    nom_lbl, nom_frac = _nominal_physics_predictions(df_pre)
    probs_mc, rem_mc, p10_mc, p90_mc = _mc_bayes_distribution(df_pre, n_mc=20000, seed=SEED + 1)

    q_nom = collision_quantities(
        df_pre["target_mass_me"].to_numpy(),
        df_pre["mass_ratio"].to_numpy(),
        df_pre["target_density"].to_numpy(),
        df_pre["projectile_density"].to_numpy(),
        df_pre["impact_velocity_kms"].to_numpy(),
        df_pre["impact_angle_deg"].to_numpy(),
    )

    out = []
    for i, (label, vals) in enumerate(PRESETS):
        bayes_idx = int(np.argmax(probs_mc[i]))
        b_idx = int(b_res["pred_idx"][i])
        a_idx = int(a_res["pred_idx"][i])
        out.append(
            {
                "name": label,
                "inputs": dict(zip(RAW_COLS, vals)),
                "physics_summary": {
                    "v_esc_kms": float(q_nom["v_esc"][i]) / 1000.0,
                    "v_ratio": float(q_nom["v_ratio"][i]),
                    "b": float(q_nom["impact_parameter"][i]),
                    "b_crit": float(q_nom["b_crit"][i]),
                    "q_ratio": float(q_nom["q_ratio"][i]),
                    "nominal_class": CLASSES[int(nom_lbl[i])],
                    "nominal_remnant_pct": float(nom_frac[i] * 100.0),
                },
                "bayes_20k": {
                    "argmax_class": CLASSES[bayes_idx],
                    "probs_pct": {c: float(probs_mc[i, ci] * 100.0) for ci, c in enumerate(CLASSES)},
                    "remnant_mean_pct": float(rem_mc[i] * 100.0),
                    "p10_pct": float(p10_mc[i] * 100.0),
                    "p90_pct": float(p90_mc[i] * 100.0),
                },
                "before": {
                    "class": CLASSES[b_idx],
                    "matches_bayes_argmax": b_idx == bayes_idx,
                    "prob_of_pred_pct": float(b_res["proba"][i, b_idx] * 100.0),
                    "bayes_prob_for_pred_pct": float(probs_mc[i, b_idx] * 100.0),
                    "remnant_pct": float(b_res["remnant"][i] * 100.0),
                    "remnant_abs_err_vs_bayes_pct_pts": float(abs(b_res["remnant"][i] - rem_mc[i]) * 100.0),
                },
                "after": {
                    "class": CLASSES[a_idx],
                    "matches_bayes_argmax": a_idx == bayes_idx,
                    "prob_of_pred_pct": float(a_res["proba"][i, a_idx] * 100.0),
                    "bayes_prob_for_pred_pct": float(probs_mc[i, a_idx] * 100.0),
                    "remnant_pct": float(a_res["remnant"][i] * 100.0),
                    "p10_pct": float(a_res["p10"][i] * 100.0),
                    "p90_pct": float(a_res["p90"][i] * 100.0),
                    "remnant_abs_err_vs_bayes_pct_pts": float(abs(a_res["remnant"][i] - rem_mc[i]) * 100.0),
                    "bayes_mean_inside_p10_p90": bool(a_res["p10"][i] <= rem_mc[i] <= a_res["p90"][i]),
                },
            }
        )
    return out


def _build_ood_and_boundary_probes() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED + 99)

    # 1. Knife-edge grazing transition around b_crit (+/- 0.002) and v/v_esc in [1.15, 2.0]
    rows_edge = []
    for _ in range(280):
        mt = float(10 ** rng.uniform(-2.0, 0.7))
        gam = float(rng.uniform(0.05, 0.95))
        rt = float(rng.choice([1500.0, 3500.0, 5500.0]))
        rp = float(rng.choice([1500.0, 3500.0, 5500.0]))
        q0 = collision_quantities(mt, gam, rt, rp, 10.0, 45.0)
        b_crit = float(q0["b_crit"])
        b_tgt = np.clip(b_crit + float(rng.choice([-0.002, 0.002])), 0.001, 0.999)
        th = float(np.degrees(np.arcsin(b_tgt)))
        v_esc_kms = float(q0["v_esc"]) / 1000.0
        v_rat = float(rng.uniform(1.15, 2.0))
        vk = min(v_esc_kms * v_rat, 150.0)
        rows_edge.append([mt, gam, rt, rp, vk, th])

    # 2. Untrained density gaps: (2000, 2500) and (4500, 5000) kg/m^3
    rows_gap = []
    for _ in range(600):
        mt = float(10 ** rng.uniform(-2.5, 0.65))
        gam = float(rng.uniform(0.02, 1.0))
        band_t = (2050.0, 2450.0) if rng.random() < 0.5 else (4550.0, 4950.0)
        band_p = (2050.0, 2450.0) if rng.random() < 0.5 else (4550.0, 4950.0)
        rt = float(rng.uniform(*band_t))
        rp = float(rng.uniform(*band_p))
        q0 = collision_quantities(mt, gam, rt, rp, 10.0, 45.0)
        v_esc_kms = float(q0["v_esc"]) / 1000.0
        v_rat = float(rng.uniform(1.0, 8.0))
        vk = float(np.clip(v_esc_kms * v_rat, 0.05, 150.0))
        th = float(np.degrees(np.arcsin(np.sqrt(rng.uniform(0.0, 0.995)))))
        rows_gap.append([mt, gam, rt, rp, vk, th])

    # 3. OOD Super-Earth masses (5.0 to 10.0 M_earth)
    rows_se = []
    for _ in range(500):
        mt = float(rng.uniform(5.05, 10.0))
        gam = float(rng.uniform(0.02, 1.0))
        rt = float(rng.uniform(3000.0, 7500.0))
        rp = float(rng.uniform(3000.0, 7500.0))
        q0 = collision_quantities(mt, gam, rt, rp, 10.0, 45.0)
        v_esc_kms = float(q0["v_esc"]) / 1000.0
        v_rat = float(rng.uniform(1.0, 8.0))
        vk = float(np.clip(v_esc_kms * v_rat, 0.5, 150.0))
        th = float(np.degrees(np.arcsin(np.sqrt(rng.uniform(0.0, 0.995)))))
        rows_se.append([mt, gam, rt, rp, vk, th])

    # 4. OOD Hypervelocity (10 < v/v_esc <= 197, up to 150 km/s)
    rows_hv = []
    for _ in range(20000):
        if len(rows_hv) >= 500:
            break
        mt = float(10 ** rng.uniform(-3.2, 0.8))
        gam = float(rng.uniform(0.01, 1.0))
        rt = float(rng.uniform(800.0, 8500.0))
        rp = float(rng.uniform(800.0, 8500.0))
        q0 = collision_quantities(mt, gam, rt, rp, 10.0, 45.0)
        v_esc_kms = float(q0["v_esc"]) / 1000.0
        max_rat = min(197.0, 150.0 / v_esc_kms)
        if max_rat <= 10.5:
            continue
        v_rat = float(rng.uniform(10.5, max_rat))
        vk = float(v_esc_kms * v_rat)
        th = float(np.degrees(np.arcsin(np.sqrt(rng.uniform(0.0, 0.995)))))
        rows_hv.append([mt, gam, rt, rp, vk, th])
    if len(rows_hv) < 500:
        raise RuntimeError(f"Only generated {len(rows_hv)} hypervelocity rows")

    return {
        "knife_edge_bcrit_pm_0.002": pd.DataFrame(rows_edge, columns=RAW_COLS),
        "untrained_density_gaps": pd.DataFrame(rows_gap, columns=RAW_COLS),
        "ood_super_earth_5_to_10_me": pd.DataFrame(rows_se, columns=RAW_COLS),
        "ood_hypervelocity_over_10_vesc": pd.DataFrame(rows_hv, columns=RAW_COLS),
    }


def _physics_audit(df_all: pd.DataFrame) -> dict:
    """Quantify physical anomalies & literature gaps across the 40,000-row dataset."""
    q = collision_quantities(
        df_all["target_mass_me"].to_numpy(),
        df_all["mass_ratio"].to_numpy(),
        df_all["target_density"].to_numpy(),
        df_all["projectile_density"].to_numpy(),
        df_all["impact_velocity_kms"].to_numpy(),
        df_all["impact_angle_deg"].to_numpy(),
        c_star=C_STAR_NOMINAL,
    )
    is_hr = df_all["outcome_name"].to_numpy() == "Hit-and-Run"
    hr_total = int(np.sum(is_hr))
    super_cat_hr = is_hr & (q["q_ratio"] > 1.8)
    super_cat_hr_n = int(np.sum(super_cat_hr))

    gap_1_mask = (df_all["target_density"] > 2000.0) & (df_all["target_density"] < 2500.0)
    gap_2_mask = (df_all["target_density"] > 4500.0) & (df_all["target_density"] < 5000.0)
    gap_p1_mask = (df_all["projectile_density"] > 2000.0) & (df_all["projectile_density"] < 2500.0)
    gap_p2_mask = (df_all["projectile_density"] > 4500.0) & (df_all["projectile_density"] < 5000.0)

    # Mass-radius constant-density check (5514 kg/m^3 at 1, 5, 10 M_earth) vs M^0.27 compressed scaling
    rock_rho = 5514.0
    m_r_table = []
    r1_m = float(body_radius(1.0 * M_EARTH, rock_rho))
    for me in (1.0, 5.0, 10.0):
        r_m = float(body_radius(me * M_EARTH, rock_rho))
        r_uncomp_re = r_m / R_EARTH
        r_comp_re = (r1_m / R_EARTH) * (me ** 0.27)
        v_e = float(collision_quantities(me, 0.1, rock_rho, rock_rho, 12.0, 30.0)["v_esc"]) / 1000.0
        v_e_comp = v_e * float(np.sqrt(r_uncomp_re / r_comp_re))
        m_r_table.append(
            {
                "mass_me": me,
                "radius_rearth": r_uncomp_re,
                "compressed_027_rearth": float(r_comp_re),
                "radius_overestimate_pct": float((r_uncomp_re / r_comp_re - 1.0) * 100.0),
                "radius_km": r_m / 1000.0,
                "v_esc_gamma01_kms": v_e,
                "v_esc_compressed_approx_kms": v_e_comp,
            }
        )

    return {
        "total_rows": int(len(df_all)),
        "hit_and_run_total": hr_total,
        "super_catastrophic_hr_count": super_cat_hr_n,
        "super_catastrophic_hr_pct_of_hr": (super_cat_hr_n / hr_total * 100.0) if hr_total else 0.0,
        "super_catastrophic_hr_max_q_ratio": float(np.max(q["q_ratio"][super_cat_hr])) if super_cat_hr_n else 0.0,
        "super_catastrophic_hr_min_remnant": float(np.min(df_all["largest_remnant_fraction"].to_numpy()[super_cat_hr])) if super_cat_hr_n else 0.0,
        "density_gap_counts": {
            "target_2000_to_2500": int(np.sum(gap_1_mask)),
            "target_4500_to_5000": int(np.sum(gap_2_mask)),
            "projectile_2000_to_2500": int(np.sum(gap_p1_mask)),
            "projectile_4500_to_5000": int(np.sum(gap_p2_mask)),
        },
        "zero_remnant_floor_rows": int(np.sum(df_all["largest_remnant_fraction"].to_numpy() == 0.0)),
        "unity_remnant_cap_rows": int(np.sum(df_all["largest_remnant_fraction"].to_numpy() == 1.0)),
        "low_q_lt_0085_eroded_label_rows": int(
            np.sum((q["q_ratio"] < 0.085) & (df_all["outcome_name"].to_numpy() == "Partial Erosion"))
        ),
        "uniform_density_mass_radius_5514": m_r_table,
    }


def _benchmark_latency(b_bundle: dict, a_bundle: dict, X_te: pd.DataFrame) -> dict:
    row1 = X_te.iloc[[0]]
    grid_rows = X_te.iloc[:1408]

    # Warmup
    _predict_before(b_bundle, row1)
    predict_bundle(a_bundle, row1, include_quantiles=True)

    b_single = []
    a_single = []
    for _ in range(15):
        t0 = time.perf_counter()
        _predict_before(b_bundle, row1)
        b_single.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        predict_bundle(a_bundle, row1, include_quantiles=True)
        a_single.append((time.perf_counter() - t0) * 1000.0)

    b_grid = []
    a_grid = []
    for _ in range(3):
        t0 = time.perf_counter()
        _predict_before(b_bundle, grid_rows)
        b_grid.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        predict_bundle(a_bundle, grid_rows, include_quantiles=True)
        a_grid.append((time.perf_counter() - t0) * 1000.0)

    return {
        "before_single_median_ms": float(np.median(b_single)),
        "after_single_median_ms": float(np.median(a_single)),
        "before_grid_1408_median_ms": float(np.median(b_grid)),
        "after_grid_1408_median_ms": float(np.median(a_grid)),
    }


def run_audit() -> dict:
    csv_sha = _sha256_file(DATA_PATH)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"data/collisions.csv SHA-256 mismatch: {csv_sha} != {EXPECTED_CSV_SHA256}")

    git_head = subprocess.check_output(["git", "log", "-1", "--oneline"], cwd=str(ROOT), text=True).strip()
    print("[1/6] Loading Before (HEAD) and After bundles...", flush=True)
    b_bundle, b_bytes, b_load_ms = _load_before_bundle()
    a_bundle, a_bytes, a_load_ms = _load_after_bundle()

    print("[2/6] Building features & 8,000-row stratified split...", flush=True)
    df = pd.read_csv(DATA_PATH)
    X_all = build_features(df)
    y_cls = df["outcome"].to_numpy(dtype=int)
    if "outcome_name" in df.columns:
        expected_names = np.array([CLASSES[i] for i in y_cls])
        if not np.array_equal(df["outcome_name"].to_numpy(), expected_names):
            raise RuntimeError("outcome integer IDs and outcome_name strings do not align")
    y_reg = df["largest_remnant_fraction"].to_numpy()

    _, X_te, _, yc_te, _, yr_te, _, df_te = train_test_split(
        X_all, y_cls, y_reg, df, test_size=0.2, stratify=y_cls, random_state=SEED
    )

    print("[3/6] Evaluating full-40k contradiction & 8k test split + 2048-MC Bayes...", flush=True)
    b_all_res = _predict_before(b_bundle, X_all)
    a_all_res = predict_bundle(a_bundle, X_all, include_quantiles=False)
    b_all_contra_n, b_all_contra_pct = _non_hr_contradiction_stats(b_all_res["pred_idx"], b_all_res["remnant"])
    a_all_contra_n, a_all_contra_pct = _non_hr_contradiction_stats(a_all_res["pred_idx"], a_all_res["remnant"])

    # Held-out 8,000 test set evaluation
    b_te = _predict_before(b_bundle, X_te)
    a_te = predict_bundle(a_bundle, X_te, include_quantiles=True)
    nom_lbl_te, nom_rem_te = _nominal_physics_predictions(df_te)

    b_metrics = _evaluate_predictions(yc_te, yr_te, b_te["pred_idx"], b_te["proba"], b_te["remnant"])
    a_metrics = _evaluate_predictions(
        yc_te, yr_te, a_te["pred_idx"], a_te["proba"], a_te["remnant"], a_te["p10"], a_te["p90"]
    )

    # Also compute Nominal & Bayes detailed per-class stats on 8k test split
    # (uses identical chunk size=500 and seed=SEED as train._compute_mc_bayes_benchmark)
    nom_proba = np.eye(4)[nom_lbl_te]
    nom_metrics = _evaluate_predictions(yc_te, yr_te, nom_lbl_te, nom_proba, nom_rem_te)
    bayes_probs_te, bayes_rem_te, bp10_te, bp90_te = _mc_bayes_distribution(df_te, n_mc=2048, seed=SEED)
    bayes_pred_te = np.argmax(bayes_probs_te, axis=1)
    bayes_metrics = _evaluate_predictions(
        yc_te, yr_te, bayes_pred_te, bayes_probs_te, bayes_rem_te, bp10_te, bp90_te
    )

    # Agreement against deterministic Bayes oracle (noiseless ceiling on 8k test)
    b_vs_bayes_acc = float(accuracy_score(bayes_pred_te, b_te["pred_idx"]) * 100.0)
    a_vs_bayes_acc = float(accuracy_score(bayes_pred_te, a_te["pred_idx"]) * 100.0)
    b_vs_bayes_prec, _, b_vs_bayes_mf1, _ = precision_recall_fscore_support(
        bayes_pred_te, b_te["pred_idx"], average="macro", zero_division=0
    )
    a_vs_bayes_prec, _, a_vs_bayes_mf1, _ = precision_recall_fscore_support(
        bayes_pred_te, a_te["pred_idx"], average="macro", zero_division=0
    )

    # HR transition zone 80% coverage for After
    b_ov_te = X_te["b_over_bcrit"].to_numpy()
    v_rat_te = X_te["velocity_over_escape"].to_numpy()
    q_rat_te = 10.0 ** X_te["log10_energy_ratio"].to_numpy()
    hr_trans_mask = (b_ov_te > 1.0) & (v_rat_te >= 1.15) & (v_rat_te <= 1.65)
    a_metrics["hr_trans_coverage_80_pct"] = float(
        np.mean((yr_te[hr_trans_mask] >= a_te["p10"][hr_trans_mask]) & (yr_te[hr_trans_mask] <= a_te["p90"][hr_trans_mask])) * 100.0
    )

    print("[4/6] Running 2,000-iter paired bootstrap CIs & McNemar test...", flush=True)
    bootstrap = _bootstrap_paired_cis(
        yc_te, yr_te, b_te["pred_idx"], b_te["proba"], b_te["remnant"], a_te["pred_idx"], a_te["proba"], a_te["remnant"]
    )

    # 12 physical/domain slices + 3 density bands on test set
    mt_te = df_te["target_mass_me"].to_numpy()
    th_te = df_te["impact_angle_deg"].to_numpy()
    gam_te = df_te["mass_ratio"].to_numpy()
    rt_te = df_te["target_density"].to_numpy()
    rp_te = df_te["projectile_density"].to_numpy()

    slice_defs = [
        ("Head-On (theta <= 15 deg)", th_te <= 15.0),
        ("Sub-Critical Oblique (b <= b_crit, theta > 15)", (b_ov_te <= 1.0) & (th_te > 15.0)),
        ("Grazing Sub-HR (b > b_crit, v/v_esc < 1.15)", (b_ov_te > 1.0) & (v_rat_te < 1.15)),
        ("HR Transition Zone (b > b_crit, 1.15 <= v/v_esc <= 1.65)", hr_trans_mask),
        ("Grazing Normal HR (b > b_crit, v/v_esc > 1.65, Q/Q* <= 1.8)", (b_ov_te > 1.0) & (v_rat_te > 1.65) & (q_rat_te <= 1.8)),
        ("Grazing Hyper-Energetic (b > b_crit, Q/Q* > 1.8)", (b_ov_te > 1.0) & (q_rat_te > 1.8)),
        ("Equal-Mass (gamma >= 0.80)", gam_te >= 0.80),
        ("Small Impactor (gamma <= 0.05)", gam_te <= 0.05),
        ("Dwarf Bodies (M_t < 0.01 M_earth)", mt_te < 0.01),
        ("Terrestrial (0.1 <= M_t <= 2.0 M_earth)", (mt_te >= 0.1) & (mt_te <= 2.0)),
        ("Super-Earths (2.0 < M_t <= 5.0 M_earth)", (mt_te > 2.0) & (mt_te <= 5.0)),
        ("Low-Energy Boundary (Q/Q* < 0.085)", q_rat_te < 0.085),
        ("Mixed Composition (|rho_t - rho_p| >= 1500)", np.abs(rt_te - rp_te) >= 1500.0),
    ]
    print("[5/6] Evaluating 13 slices, 5 presets (20k-MC Bayes), and 4 OOD/boundary probes...", flush=True)
    slices = [
        _slice_summary(sname, smask, yc_te, yr_te, b_te, a_te, nom_lbl_te, bayes_pred_te)
        for sname, smask in slice_defs
        if int(np.sum(smask)) > 0
    ]

    presets = _evaluate_presets(b_bundle, a_bundle)
    probes = _build_ood_and_boundary_probes()
    probe_results = [
        _evaluate_probe_against_bayes(pname, pdf, b_bundle, a_bundle, n_mc=512)
        for pname, pdf in probes.items()
    ]

    print("[6/6] Benchmarking latency & auditing dataset physics...", flush=True)
    latency = _benchmark_latency(b_bundle, a_bundle, X_te)
    physics_audit = _physics_audit(df)

    return {
        "provenance": {
            "git_head": git_head,
            "data_csv_sha256": csv_sha,
            "before_model_name": str(b_bundle.get("selected_model")),
            "after_model_name": str(a_bundle.get("selected_model")),
            "before_size_bytes": b_bytes,
            "after_size_bytes": a_bytes,
            "before_cold_load_ms": b_load_ms,
            "after_cold_load_ms": a_load_ms,
            **latency,
            "features_match": bool(b_bundle["features"] == a_bundle["features"] == ALL_FEATURES),
            "full_40k_non_hr_contradiction": {
                "before_count": b_all_contra_n,
                "before_pct": b_all_contra_pct,
                "after_count": a_all_contra_n,
                "after_pct": a_all_contra_pct,
            },
        },
        "test_split_8k": {
            "before": b_metrics,
            "after": a_metrics,
            "nominal_physics": nom_metrics,
            "bayes_2048mc": bayes_metrics,
            "bayes_agreement": {
                "before_accuracy_vs_bayes_pct": b_vs_bayes_acc,
                "after_accuracy_vs_bayes_pct": a_vs_bayes_acc,
                "before_macro_precision_vs_bayes_pct": float(b_vs_bayes_prec * 100.0),
                "after_macro_precision_vs_bayes_pct": float(a_vs_bayes_prec * 100.0),
                "before_macro_f1_vs_bayes_pct": float(b_vs_bayes_mf1 * 100.0),
                "after_macro_f1_vs_bayes_pct": float(a_vs_bayes_mf1 * 100.0),
            },
            "bootstrap_95_ci": bootstrap,
        },
        "slices": slices,
        "presets": presets,
        "ood_and_boundary_probes": probe_results,
        "physics_audit": physics_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Neurova Before-vs-After ML & Physics Audit")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    results = run_audit()
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    b = results["test_split_8k"]["before"]
    a = results["test_split_8k"]["after"]
    ba = results["test_split_8k"]["bayes_agreement"]
    ci = results["test_split_8k"]["bootstrap_95_ci"]

    print(f"CSV SHA-256: {results['provenance']['data_csv_sha256']} (VERIFIED)")
    print(f"Before Model: {results['provenance']['before_model_name']} ({results['provenance']['before_size_bytes']/1024:.1f} KB)")
    print(f"After  Model: {results['provenance']['after_model_name']} ({results['provenance']['after_size_bytes']/1024:.1f} KB)")
    print(
        f"Test Accuracy: Before={b['accuracy_pct']:.2f}% | After={a['accuracy_pct']:.2f}% "
        f"| Delta={ci['delta_accuracy_pct_pts']['mean_delta']:+.2f} pts "
        f"[{ci['delta_accuracy_pct_pts']['ci95_lo']:+.2f}, {ci['delta_accuracy_pct_pts']['ci95_hi']:+.2f}] "
        f"(McNemar p={ci['mcnemar']['p_value']:.4f})"
    )
    print(
        f"Vs Bayes Ceiling Accuracy: Before={ba['before_accuracy_vs_bayes_pct']:.2f}% | "
        f"After={ba['after_accuracy_vs_bayes_pct']:.2f}%"
    )
    print(
        f"Macro Precision / F1: Before={b['macro_precision_pct']:.2f}%/{b['macro_f1_pct']:.2f}% | "
        f"After={a['macro_precision_pct']:.2f}%/{a['macro_f1_pct']:.2f}%"
    )
    print(
        f"Log-Loss / ECE: Before={b['log_loss']:.4f}/{b['ece']:.4f} | "
        f"After={a['log_loss']:.4f}/{a['ece']:.4f}"
    )
    print(
        f"Remnant R2 / MAE: Before={b['r2']:.4f}/{b['mae_pct_pts']:.2f} pts | "
        f"After={a['r2']:.4f}/{a['mae_pct_pts']:.2f} pts | 80% Cov={a['coverage_80_pct']:.2f}%"
    )
    print(
        f"40k Non-HR Contradictions: Before={results['provenance']['full_40k_non_hr_contradiction']['before_count']} "
        f"({results['provenance']['full_40k_non_hr_contradiction']['before_pct']:.2f}%) | "
        f"After={results['provenance']['full_40k_non_hr_contradiction']['after_count']} "
        f"({results['provenance']['full_40k_non_hr_contradiction']['after_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
