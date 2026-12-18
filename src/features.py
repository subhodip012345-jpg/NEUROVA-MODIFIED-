"""Feature engineering and hierarchical regime-conditional inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from physics import CLASSES, collision_quantities

RAW_FEATURES = [
    "target_mass_me",
    "mass_ratio",
    "target_density",
    "projectile_density",
    "impact_velocity_kms",
    "impact_angle_deg",
]

ENGINEERED_FEATURES = [
    "escape_velocity_kms",
    "velocity_over_escape",
    "impact_parameter",
    "b_over_bcrit",
    "interacting_fraction",
    "log10_energy_ratio",
    "log10_total_mass_me",
    "target_mass_fraction",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
STACKED_COLUMNS = ["remnant_pred", "remnant_width"]
STACKED_FEATURES = ALL_FEATURES + STACKED_COLUMNS

QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

HR_HGB_FEATURES = [
    "is_grazing",
    "inv_velocity_over_escape",
    "log_v_ratio_tanh",
    "b_margin",
]

HR_MLP_FEATURES = [
    "is_grazing",
    "b_over_bcrit",
    "b_margin",
    "inv_velocity_over_escape",
    "log_v_ratio_tanh",
    "target_mass_fraction",
    "q_ratio_tanh",
]

NONHR_REG_FEATURES = [
    "log10_energy_ratio",
    "q_ratio_tanh",
    "interacting_fraction",
    "b_over_bcrit",
    "b_margin",
    "inv_velocity_over_escape",
    "log_v_ratio_tanh",
    "target_mass_fraction",
    "log10_mass_ratio",
    "log10_total_mass_me",
    "log10_density_ratio",
]

HR_REG_FEATURES = [
    "target_mass_fraction",
    "mass_ratio",
    "log10_mass_ratio",
    "log10_energy_ratio",
    "q_ratio_tanh",
    "interacting_fraction",
    "b_over_bcrit",
    "b_margin",
    "inv_velocity_over_escape",
    "log_v_ratio_tanh",
    "log10_density_ratio",
    "log10_total_mass_me",
]

NONHR_CLF_STACK_COLS = [
    "rem_nonhr",
    "q10_nonhr",
    "q50_nonhr",
    "q90_nonhr",
    "q_width_nonhr",
    "p_pm_q",
    "p_pe_q",
    "p_cd_q",
]

NONHR_CLF_HGB_FEATURES = NONHR_REG_FEATURES + NONHR_CLF_STACK_COLS

NONHR_CLF_MLP_FEATURES = [
    "log10_energy_ratio_clip",
    "q_ratio_tanh",
    "interacting_fraction",
] + NONHR_CLF_STACK_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated features to the six raw inputs."""
    q = collision_quantities(
        df["target_mass_me"],
        df["mass_ratio"],
        df["target_density"],
        df["projectile_density"],
        df["impact_velocity_kms"],
        df["impact_angle_deg"],
    )
    out = df[RAW_FEATURES].copy()
    out["escape_velocity_kms"] = q["v_esc"] / 1e3
    out["velocity_over_escape"] = q["v_ratio"]
    out["impact_parameter"] = q["impact_parameter"]
    out["b_over_bcrit"] = q["impact_parameter"] / q["b_crit"]
    out["interacting_fraction"] = q["alpha"]
    out["log10_energy_ratio"] = np.log10(np.clip(q["q_ratio"], 1e-12, None))
    out["log10_total_mass_me"] = np.log10(q["m_total"] / 5.972e24)
    out["target_mass_fraction"] = q["target_mass_fraction"]
    return out[ALL_FEATURES]


def derive_ood_safe_features(X: pd.DataFrame) -> pd.DataFrame:
    """Derive bounded and log-scaled features from the 14 base features."""
    out = X[ALL_FEATURES].copy()
    gamma = np.clip(out["mass_ratio"].to_numpy(dtype=float), 1e-6, 1.0)
    rho_t = np.clip(out["target_density"].to_numpy(dtype=float), 1.0, None)
    rho_p = np.clip(out["projectile_density"].to_numpy(dtype=float), 1.0, None)
    b = np.clip(out["impact_parameter"].to_numpy(dtype=float), 0.0, 1.0)
    b_crit = 1.0 / (1.0 + (gamma * (rho_t / rho_p)) ** (1.0 / 3.0))
    b_over_bcrit = out["b_over_bcrit"].to_numpy(dtype=float)
    v_ratio = np.clip(out["velocity_over_escape"].to_numpy(dtype=float), 1.0, None)
    log10_q = out["log10_energy_ratio"].to_numpy(dtype=float)

    out["is_grazing"] = (b_over_bcrit > 1.0).astype(float)
    out["b_margin"] = b - b_crit
    out["inv_velocity_over_escape"] = 1.0 / v_ratio
    out["log_v_ratio_tanh"] = np.tanh(np.log(v_ratio))
    out["log10_mass_ratio"] = np.log10(gamma)
    out["log10_density_ratio"] = np.log10(rho_t / rho_p)
    out["q_ratio_tanh"] = np.tanh(log10_q / 2.0)
    out["log10_energy_ratio_clip"] = np.clip(log10_q, -5.0, 2.5)
    return out


def probs_to_logits(proba_1d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert binary probabilities to clipped log-odds."""
    p = np.clip(proba_1d, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def probs_to_logp(proba_2d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert multi-class probabilities to clipped log-probabilities."""
    return np.log(np.clip(proba_2d, eps, 1.0))


def nonhr_threshold_probs(
    q_nonhr: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS
) -> np.ndarray:
    """Estimate P(PM), P(PE), P(CD) from interpolated non-HR quantile CDF."""
    qm = np.clip(np.maximum.accumulate(q_nonhr, axis=1), 0.0, 1.0)
    taus = np.asarray(levels, dtype=float)
    ts = np.concatenate([[0.0], taus, [1.0]])
    n = len(qm)
    f_050 = np.empty(n, dtype=float)
    f_095 = np.empty(n, dtype=float)
    for i in range(n):
        xs = np.concatenate([[0.0], qm[i], [1.0]])
        f_050[i] = np.interp(0.50, xs, ts)
        f_095[i] = np.interp(0.95, xs, ts)
    p_pm = np.clip(1.0 - f_095, 1e-4, 1.0)
    p_cd = np.clip(f_050, 1e-4, 1.0)
    p_pe = np.clip(f_095 - f_050, 1e-4, 1.0)
    total = p_pm + p_pe + p_cd
    return np.column_stack([p_pm / total, p_pe / total, p_cd / total])


def build_nonhr_clf_features(
    X_ext: pd.DataFrame,
    rem_nonhr: np.ndarray,
    q_nonhr: np.ndarray,
    levels: tuple[float, ...] = QUANTILE_LEVELS,
) -> pd.DataFrame:
    """Construct feature matrix for the 3-class non-Hit-and-Run classifier."""
    out = X_ext[NONHR_REG_FEATURES + ["log10_energy_ratio_clip"]].copy()
    qm = np.clip(np.maximum.accumulate(q_nonhr, axis=1), 0.0, 1.0)
    q_probs = nonhr_threshold_probs(qm, levels)
    idx_10 = levels.index(0.10)
    idx_50 = levels.index(0.50)
    idx_90 = levels.index(0.90)
    out["rem_nonhr"] = np.clip(rem_nonhr, 0.0, 1.0)
    out["q10_nonhr"] = qm[:, idx_10]
    out["q50_nonhr"] = qm[:, idx_50]
    out["q90_nonhr"] = qm[:, idx_90]
    out["q_width_nonhr"] = qm[:, idx_90] - qm[:, idx_10]
    out["p_pm_q"] = q_probs[:, 0]
    out["p_pe_q"] = q_probs[:, 1]
    out["p_cd_q"] = q_probs[:, 2]
    return out


def compute_mixture_quantiles(
    p_hr: np.ndarray,
    q_hr: np.ndarray,
    q_nonhr: np.ndarray,
    levels: tuple[float, ...] = QUANTILE_LEVELS,
    targets: tuple[float, float] = (0.10, 0.90),
    grid_n: int = 401,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the regime-mixture CDF F(y|x) = p_hr*F_hr + (1-p_hr)*F_nonhr vectorized."""
    qh_s = np.clip(np.maximum.accumulate(q_hr, axis=1), 0.0, 1.0)
    qn_s = np.clip(np.maximum.accumulate(q_nonhr, axis=1), 0.0, 1.0)
    taus = np.asarray(levels, dtype=float)
    ys_grid = np.linspace(0.0, 1.0, grid_n)
    y_exp = ys_grid[None, :]
    out = np.empty((len(p_hr), len(targets)), dtype=float)

    def _eval_cdf_batch(q_batch: np.ndarray) -> np.ndarray:
        cdf = np.zeros((len(q_batch), grid_n), dtype=float)
        for k in range(q_batch.shape[1] - 1):
            q0 = q_batch[:, k : k + 1]
            q1 = q_batch[:, k + 1 : k + 2]
            denom = np.where(q1 > q0, q1 - q0, 1.0)
            frac = np.clip((y_exp - q0) / denom, 0.0, 1.0)
            seg_val = taus[k] + frac * (taus[k + 1] - taus[k])
            cdf = np.where((y_exp >= q0) & (y_exp <= q1), seg_val, cdf)
        return np.where(y_exp >= q_batch[:, -1:], 1.0, cdf)

    for start in range(0, len(p_hr), 2048):
        end = min(start + 2048, len(p_hr))
        fh = _eval_cdf_batch(qh_s[start:end])
        fn = _eval_cdf_batch(qn_s[start:end])
        f_mix = p_hr[start:end, None] * fh + (1.0 - p_hr[start:end, None]) * fn
        for ti, tgt in enumerate(targets):
            out[start:end, ti] = ys_grid[np.argmax(f_mix >= tgt, axis=1)]
    return out[:, 0], out[:, 1]


def append_remnant_features(
    X: pd.DataFrame, rem_p50: np.ndarray, rem_p10: np.ndarray, rem_p90: np.ndarray
) -> pd.DataFrame:
    """Attach clipped remnant point and interval-width features for stacked classification."""
    out = X[ALL_FEATURES].copy()
    rem = np.clip(rem_p50, 0.0, 1.0)
    lo = np.clip(np.minimum(rem_p10, rem), 0.0, 1.0)
    hi = np.clip(np.maximum(rem_p90, rem), 0.0, 1.0)
    out["remnant_pred"] = rem
    out["remnant_width"] = hi - lo
    return out[STACKED_FEATURES]


def reconcile_regimes(proba: np.ndarray, remnant_nonhr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align non-Hit-and-Run predictions with non-HR remnant thresholds without cross-regime overrides."""
    raw_idx = np.argmax(proba, axis=1)
    mass_cls = np.where(remnant_nonhr >= 0.95, 0, np.where(remnant_nonhr >= 0.5, 1, 2))
    final_idx = np.where(raw_idx == 3, 3, mass_cls)
    return final_idx.astype(int), raw_idx.astype(int)


def _predict_hierarchical_core(
    components: dict, X: pd.DataFrame, include_quantiles: bool = True
) -> dict[str, np.ndarray]:
    """Run hierarchical HR detection, regime-conditional regression, and mixture conformal bands."""
    X_ext = derive_ood_safe_features(X)
    p_hr_h = components["hr_hgb"].predict_proba(X_ext[HR_HGB_FEATURES])[:, 1]
    p_hr_m = components["hr_mlp"].predict_proba(X_ext[HR_MLP_FEATURES])[:, 1]
    p_hr = components["hr_cal"].predict_proba(
        np.column_stack([probs_to_logits(p_hr_h), probs_to_logits(p_hr_m)])
    )[:, 1]

    rem_nh = np.clip(components["reg_nonhr"].predict(X_ext[NONHR_REG_FEATURES]), 0.0, 1.0)
    levels = tuple(components.get("quantile_levels", QUANTILE_LEVELS))
    q_nh = np.column_stack(
        [components["q_nonhr"][q].predict(X_ext[NONHR_REG_FEATURES]) for q in levels]
    )

    X_nh = build_nonhr_clf_features(X_ext, rem_nh, q_nh, levels)
    p_nh_h = components["nonhr_hgb"].predict_proba(X_nh[NONHR_CLF_HGB_FEATURES])
    p_nh_m = components["nonhr_mlp"].predict_proba(X_nh[NONHR_CLF_MLP_FEATURES])
    p_nh = components["nonhr_cal"].predict_proba(
        np.hstack([probs_to_logp(p_nh_h), probs_to_logp(p_nh_m)])
    )

    proba = np.column_stack([(1.0 - p_hr)[:, None] * p_nh, p_hr[:, None]])
    pred_idx, raw_idx = reconcile_regimes(proba, rem_nh)

    rem_hr = np.clip(components["reg_hr"].predict(X_ext[HR_REG_FEATURES]), 0.0, 1.0)
    rem = np.where(pred_idx == 3, rem_hr, rem_nh)

    out: dict[str, np.ndarray] = {
        "pred_idx": pred_idx,
        "raw_idx": raw_idx,
        "proba": proba,
        "remnant": rem,
        "remnant_hr": rem_hr,
        "remnant_nonhr": rem_nh,
        "p_hr": p_hr,
    }
    if include_quantiles:
        q_hr = np.column_stack(
            [components["q_hr"][q].predict(X_ext[HR_REG_FEATURES]) for q in levels]
        )
        mix_p10, mix_p90 = compute_mixture_quantiles(p_hr, q_hr, q_nh, levels)
        delta = float(components.get("conformal_delta", 0.0))
        lo = np.clip(np.minimum(mix_p10, rem) - delta, 0.0, 1.0)
        hi = np.clip(np.maximum(mix_p90, rem) + delta, 0.0, 1.0)
        out["p10"] = lo
        out["p90"] = hi
    return out


class HierarchicalCollisionClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible 4-class hierarchical classifier over base ALL_FEATURES."""

    def __init__(self, components: dict):
        self.components = components
        self.classes_ = np.arange(len(CLASSES))

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _predict_hierarchical_core(self.components, X, include_quantiles=False)["proba"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _predict_hierarchical_core(self.components, X, include_quantiles=False)["pred_idx"]


class RegimeConditionalRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-compatible regime-conditional remnant regressor over base ALL_FEATURES."""

    def __init__(self, components: dict):
        self.components = components

    def fit(self, X, y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _predict_hierarchical_core(self.components, X, include_quantiles=False)["remnant"]


def predict_bundle(
    bundle: dict, X: pd.DataFrame, include_quantiles: bool = True
) -> dict[str, np.ndarray]:
    """Run regime-conditional classification, point regression, and P10/P90 inference."""
    if bundle.get("architecture") == "hierarchical_regime_conditional":
        return _predict_hierarchical_core(bundle["components"], X, include_quantiles=include_quantiles)

    rem = np.clip(bundle["regressor"].predict(X), 0.0, 1.0)
    reg_p10 = bundle.get("regressor_p10")
    reg_p90 = bundle.get("regressor_p90")
    raw_p10 = reg_p10.predict(X) if reg_p10 is not None else rem
    raw_p90 = reg_p90.predict(X) if reg_p90 is not None else rem
    lo = np.clip(np.minimum(raw_p10, rem), 0.0, 1.0)
    hi = np.clip(np.maximum(raw_p90, rem), 0.0, 1.0)

    X_clf = append_remnant_features(X, rem, lo, hi) if bundle.get("stacked") else X
    proba = bundle["classifier"].predict_proba(X_clf)
    pred_idx, raw_idx = reconcile_regimes(proba, rem)
    return {
        "pred_idx": pred_idx,
        "raw_idx": raw_idx,
        "proba": proba,
        "remnant": rem,
        "p10": lo,
        "p90": hi,
    }
