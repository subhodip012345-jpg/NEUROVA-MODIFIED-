"""Scenario-by-scenario planetary collision physics invariants & ML regression tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features, predict_bundle  # noqa: E402
from physics import (  # noqa: E402
    CLASSES,
    C_STAR_NOMINAL,
    HR_VELOCITY_NOMINAL,
    M_EARTH,
    R_EARTH,
    body_radius,
    collision_quantities,
    outcome,
    remnant_fraction,
)

RAW_COLS = [
    "target_mass_me",
    "mass_ratio",
    "target_density",
    "projectile_density",
    "impact_velocity_kms",
    "impact_angle_deg",
]

UI_PRESETS = [
    ("Preset 01: Moon-forming giant impact", [0.9, 0.12, 5200.0, 4500.0, 10.0, 45.0], "Perfect Merger"),
    ("Preset 02: Gentle accretion", [1.0, 0.05, 3500.0, 3500.0, 12.0, 30.0], "Perfect Merger"),
    ("Preset 03: Grazing hit-and-run", [0.8, 0.3, 5000.0, 5000.0, 14.0, 58.0], "Hit-and-Run"),
    ("Preset 04: Head-on catastrophe", [0.5, 0.8, 3000.0, 3000.0, 30.0, 5.0], "Catastrophic Disruption"),
    ("Preset 05: Icy dwarf-planet impact", [0.0022, 0.12, 1900.0, 1700.0, 1.5, 45.0], "Hit-and-Run"),
]


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(ROOT / "models" / "collision_model.joblib")


def test_body_radius_conserves_spherical_mass_and_density():
    # Arrange
    test_cases = [
        (0.0022 * M_EARTH, 1700.0),
        (1.0 * M_EARTH, 5514.0),
        (5.0 * M_EARTH, 3500.0),
        (10.0 * M_EARTH, 7800.0),
    ]

    for mass_kg, rho in test_cases:
        # Act
        radius_m = body_radius(mass_kg, rho)
        reconstructed_mass = (4.0 / 3.0) * math.pi * (radius_m ** 3) * rho

        # Assert
        assert reconstructed_mass == pytest.approx(mass_kg, rel=1e-12)


def test_interacting_fraction_bounds_across_head_on_and_tangential_angles():
    # Arrange / Act
    q_head_on = collision_quantities(1.0, 0.3, 4000.0, 4000.0, 12.0, 0.0)
    q_mid = collision_quantities(1.0, 0.3, 4000.0, 4000.0, 12.0, 45.0)
    q_tangential = collision_quantities(1.0, 0.3, 4000.0, 4000.0, 12.0, 90.0)

    # Assert
    assert q_head_on["impact_parameter"] == pytest.approx(0.0, abs=1e-12)
    assert q_head_on["alpha"] == pytest.approx(1.0, abs=1e-12)
    assert 1e-6 < q_mid["alpha"] < 1.0
    assert q_tangential["impact_parameter"] == pytest.approx(1.0, abs=1e-12)
    assert q_tangential["alpha"] == pytest.approx(1e-6, abs=1e-12)
    assert math.isfinite(q_tangential["q_ratio"])


def test_impact_energy_scales_quadratically_with_velocity_and_erodes_monotonically():
    # Arrange
    velocities = [6.0, 12.0, 24.0, 48.0]

    # Act
    quants = [collision_quantities(1.0, 0.4, 3500.0, 3500.0, v, 10.0) for v in velocities]
    labels = [int(outcome(q)[0]) for q in quants]
    remnants = [float(outcome(q)[1]) for q in quants]

    # Assert: Q_R / Q*_RD scales as v^2 because Q*_RD depends only on masses/densities/b/c*
    assert quants[1]["q_ratio"] == pytest.approx(4.0 * quants[0]["q_ratio"], rel=1e-12)
    assert quants[2]["q_ratio"] == pytest.approx(16.0 * quants[0]["q_ratio"], rel=1e-12)
    assert all(remnants[i] >= remnants[i + 1] for i in range(len(remnants) - 1))
    assert labels[0] == 0  # Perfect Merger at low head-on speed
    assert labels[-1] == 2  # Catastrophic Disruption at hypervelocity head-on


def test_remnant_fraction_piecewise_continuity_at_regime_thresholds():
    # Arrange
    q_grid = np.array([0.0, 0.10 - 1e-9, 0.10 + 1e-9, 1.0 - 1e-9, 1.0 + 1e-9, 1.8 - 1e-9, 1.8 + 1e-9, 3.0])

    # Act
    rem = remnant_fraction(q_grid)

    # Assert: piecewise continuous from 1.0 -> 0.95 (q=0.10) -> 0.50 (q=1.0) -> 0.10 (q=1.8) -> (q/1.8)^-1.5 tail
    assert rem[0] == pytest.approx(1.0)
    assert rem[1] == pytest.approx(rem[2], abs=1e-5)
    assert rem[2] == pytest.approx(0.95, abs=1e-5)
    assert rem[3] == pytest.approx(rem[4], abs=1e-5)
    assert rem[4] == pytest.approx(0.50, abs=1e-5)
    assert rem[5] == pytest.approx(rem[6], abs=1e-5)
    assert rem[6] == pytest.approx(0.10, abs=1e-5)
    assert rem[7] == pytest.approx(0.10 * ((3.0 / 1.8) ** -1.5), rel=1e-12)
    assert 0.0 < rem[7] < 0.10


@pytest.mark.parametrize("name,inputs,expected_outcome", UI_PRESETS)
def test_nominal_physics_and_after_model_agree_across_all_ui_presets(bundle, name, inputs, expected_outcome):
    # Arrange
    q_nom = collision_quantities(*inputs)
    nom_lbl, _ = outcome(q_nom, hr_velocity=HR_VELOCITY_NOMINAL, frac_noise=0.0)
    df = pd.DataFrame([inputs], columns=RAW_COLS)
    X = build_features(df)

    # Act
    pred = predict_bundle(bundle, X, include_quantiles=True)
    pred_name = CLASSES[int(pred["pred_idx"][0])]
    rem = float(pred["remnant"][0])
    p10 = float(pred["p10"][0])
    p90 = float(pred["p90"][0])

    # Assert
    assert CLASSES[int(nom_lbl)] == expected_outcome, f"{name} nominal mismatch"
    assert pred_name == expected_outcome, f"{name} model mismatch"
    assert 0.0 <= p10 <= rem <= p90 <= 1.0


def test_model_zero_non_hr_contradictions_across_diverse_stress_scenarios(bundle):
    # Arrange: 100 edge, mixed-density, gap, OOD super-Earth, and 150 km/s hypervelocity cases
    rng = np.random.default_rng(123)
    rows = []
    for _ in range(100):
        mt = float(10 ** rng.uniform(-3.2, 1.0))  # up to 10 M_earth (OOD)
        gam = float(rng.uniform(0.01, 1.0))
        rt = float(rng.uniform(500.0, 9000.0))    # includes untrained density gaps
        rp = float(rng.uniform(500.0, 9000.0))
        vk = float(rng.uniform(0.05, 150.0))      # includes hypervelocity to 150 km/s
        th = float(rng.uniform(0.0, 90.0))        # includes exact 0 and 90 deg
        rows.append([mt, gam, rt, rp, vk, th])
    df = pd.DataFrame(rows, columns=RAW_COLS)
    X = build_features(df)

    # Act
    pred = predict_bundle(bundle, X, include_quantiles=True)
    cls_idx = pred["pred_idx"]
    rem = pred["remnant"]

    # Assert: quantile bounds strictly ordered & non-HR labels never contradict remnant thresholds
    assert np.all((pred["p10"] >= 0.0) & (pred["p10"] <= rem) & (rem <= pred["p90"]) & (pred["p90"] <= 1.0))
    non_hr = cls_idx != 3
    expected_non_hr = np.where(rem >= 0.95, 0, np.where(rem >= 0.5, 1, 2))
    assert np.array_equal(cls_idx[non_hr], expected_non_hr[non_hr])


def test_documented_physics_simplifications_remain_intact_as_audited():
    """Verify the documented physics discrepancies in src/physics.py without modifying it."""
    # Arrange 1: super-catastrophic grazing collision (Q_R / Q*_RD > 1.8, observed CSV regime)
    q_hyper_hr = collision_quantities(0.30, 0.76, 6253.0, 6393.0, 73.2, 37.2)
    lbl_hr, rem_hr = outcome(q_hyper_hr, hr_velocity=HR_VELOCITY_NOMINAL, frac_noise=0.0)

    # Arrange 2: constant HR velocity threshold across different mass ratios/angles
    q_small_b = collision_quantities(1.0, 0.1, 4000.0, 4000.0, 1.0, 60.0)
    v_esc_kms = float(q_small_b["v_esc"]) / 1000.0
    q_just_below = collision_quantities(1.0, 0.1, 4000.0, 4000.0, 1.39 * v_esc_kms, 60.0)
    q_just_above = collision_quantities(1.0, 0.1, 4000.0, 4000.0, 1.41 * v_esc_kms, 60.0)

    # Arrange 3: uniform-density radius scaling R ~ M^(1/3) at 10 M_earth
    r1 = body_radius(1.0 * M_EARTH, 5514.0)
    r10 = body_radius(10.0 * M_EARTH, 5514.0)

    # Assert
    assert q_hyper_hr["q_ratio"] > 1.8
    assert CLASSES[int(lbl_hr)] == "Hit-and-Run"
    assert float(rem_hr) >= 0.75 * float(q_hyper_hr["target_mass_fraction"]) - 1e-12
    assert CLASSES[int(outcome(q_just_below)[0])] != "Hit-and-Run"
    assert CLASSES[int(outcome(q_just_above)[0])] == "Hit-and-Run"
    assert (r10 / r1) == pytest.approx(10.0 ** (1.0 / 3.0), rel=1e-12)
