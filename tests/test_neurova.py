"""Automated unit and API integration tests for Neurova."""
from __future__ import annotations

import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app as web_app  # noqa: E402
from features import ALL_FEATURES, RAW_FEATURES, build_features  # noqa: E402
from physics import CLASSES, collision_quantities, outcome  # noqa: E402


@pytest.fixture()
def client():
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client()


def test_physics_and_features_contract():
    q = collision_quantities(1.0, 0.1, 5500.0, 3500.0, 15.0, 45.0)
    assert 0.0 < float(q["alpha"]) <= 1.0
    assert float(q["v_esc"]) > 0.0
    label, frac = outcome(q)
    assert int(label) in range(len(CLASSES))
    assert 0.0 <= float(frac) <= 1.0

    df = pd.DataFrame([{
        "target_mass_me": 1.0,
        "mass_ratio": 0.1,
        "target_density": 5500.0,
        "projectile_density": 3500.0,
        "impact_velocity_kms": 15.0,
        "impact_angle_deg": 45.0,
    }])
    feats = build_features(df)
    assert list(feats.columns) == ALL_FEATURES
    assert np.all(np.isfinite(feats.to_numpy()))


def test_model_loads_without_version_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = web_app.joblib.load(web_app.MODEL_PATH)
    assert set(["classifier", "regressor", "features", "classes"]).issubset(bundle.keys())
    inconsistent = [w for w in caught if "InconsistentVersionWarning" in type(w.message).__name__]
    assert inconsistent == []

    sample = build_features(pd.DataFrame([{
        "target_mass_me": 0.9,
        "mass_ratio": 0.12,
        "target_density": 5200.0,
        "projectile_density": 4500.0,
        "impact_velocity_kms": 10.0,
        "impact_angle_deg": 45.0,
    }]))
    proba = bundle["classifier"].predict_proba(sample)
    pred = bundle["classifier"].predict(sample)
    rem = bundle["regressor"].predict(sample)
    assert proba.shape == (1, len(CLASSES))
    assert int(pred[0]) in range(len(CLASSES))
    assert 0.0 <= float(rem[0]) <= 1.0


def test_static_and_meta_endpoints(client):
    home = client.get("/")
    assert home.status_code == 200
    assert home.headers.get("X-Content-Type-Options") == "nosniff"
    assert home.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert b"tokens.css" not in home.data
    assert b"design-system" not in home.data
    assert b"NV-DS-01" not in home.data
    assert b"VIEW SPEC" not in home.data
    assert b"Chakra+Petch" in home.data
    assert b"Azeret+Mono" in home.data
    assert b"Exo+2" in home.data
    assert b"Neonderthaw" in home.data
    assert b"Space+Grotesk" not in home.data
    assert b"IBM+Plex+Mono" not in home.data
    assert b'id="doom-loader"' in home.data
    assert b'id="doom-watermark"' in home.data
    assert b'id="doom-watermark-stage"' in home.data
    assert b"Prediction of Planetary Collision" in home.data
    assert b"doom-progress-track" in home.data
    assert b'id="chart-cm"' in home.data
    assert b'id="chart-imp"' in home.data
    assert b'id="chart-reg-canvas"' in home.data
    assert b'id="chart-dist"' in home.data
    assert b'id="replay-eval-plots"' in home.data
    assert b"static/plots/" not in home.data
    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/design-system").status_code == 404
    assert client.get("/static/tokens.css").status_code == 404
    style_css = client.get("/static/style.css")
    assert style_css.status_code == 200
    assert b"NV-DS-01" not in style_css.data
    assert b"Design System" not in style_css.data
    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert b"initSectionTabs" in app_js.data

    assert b'id="simulator-section"' in home.data
    assert b'id="eval-section"' in home.data
    assert b'id="physics-section"' in home.data
    assert b'id="site-footer"' in home.data
    assert b'href="#simulator-section"' in home.data
    assert b'href="#eval-section"' in home.data
    assert b'href="#physics-section"' in home.data
    assert b'href="#site-footer"' in home.data
    assert web_app.PROJECT_META["team_name"].encode("utf-8") in home.data
    assert web_app.PROJECT_META["license_name"].encode("utf-8") in home.data
    assert web_app.PROJECT_META["repo_url"].encode("utf-8") in home.data
    assert b"Leinhardt" in home.data
    assert b"Genda" in home.data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    limits = client.get("/api/limits")
    assert limits.status_code == 200
    assert set(limits.get_json().keys()) == set(RAW_FEATURES)

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    metrics_json = metrics.get_json()
    assert "classification" in metrics_json
    assert "regressor_selection" in metrics_json
    assert metrics_json["selected_model"] in metrics_json["model_selection"]
    assert metrics_json["classification"]["reconciled_disagreement_rate"] == 0.0
    assert metrics_json["classification"]["accuracy"] >= 0.92
    assert metrics_json["classification"]["macro_f1"] >= 0.91
    assert metrics_json["classification"]["log_loss"] <= 0.176
    assert 0.77 <= metrics_json["regression"]["interval_coverage_80"] <= 0.84
    assert 0.77 <= metrics_json["hr_transition_zone"]["coverage_80"] <= 0.85
    assert "bayes_benchmark" in metrics_json
    assert "ood_validation" in metrics_json

    not_found = client.get("/api/does-not-exist")
    assert not_found.status_code == 404
    assert "error" in not_found.get_json()

    method_err = client.get("/api/predict")
    assert method_err.status_code == 405
    assert "error" in method_err.get_json()


@pytest.mark.parametrize("vals", [
    [0.9, 0.12, 5200, 4500, 10, 45],
    [1.0, 0.05, 3500, 3500, 12, 30],
    [0.8, 0.3, 5000, 5000, 14, 58],
    [0.5, 0.8, 3000, 3000, 30, 5],
    [0.0022, 0.12, 1900, 1700, 1.5, 45],
    [0.0005, 0.01, 500, 500, 0.05, 0],
    [10.0, 1.0, 9000, 9000, 150.0, 90],
])
def test_predict_presets_and_boundaries(client, vals):
    payload = dict(zip(RAW_FEATURES, vals))
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["prediction"] in CLASSES
    assert data["physics_reference"] in CLASSES
    assert 0.0 <= data["largest_remnant_fraction"] <= 1.0
    assert 0.0 <= data["physics_remnant_fraction"] <= 1.0
    interval = data["remnant_interval"]
    assert 0.0 <= interval["p10"] <= interval["p50"] <= interval["p90"] <= 1.0
    assert data["remnant_p10"] == pytest.approx(interval["p10"])
    assert data["remnant_p90"] == pytest.approx(interval["p90"])
    assert pytest.approx(sum(data["probabilities"].values()), rel=1e-5) == 1.0


@pytest.mark.parametrize("bad_override", [
    {"target_mass_me": True},
    {"impact_velocity_kms": False},
    {"impact_velocity_kms": 151.36},
    {"target_mass_me": 0.0},
    {"mass_ratio": "abc"},
    {"impact_angle_deg": 91.0},
])
def test_predict_rejects_invalid_inputs(client, bad_override):
    payload = {
        "target_mass_me": 0.9,
        "mass_ratio": 0.12,
        "target_density": 5200,
        "projectile_density": 4500,
        "impact_velocity_kms": 10,
        "impact_angle_deg": 45,
    }
    payload.update(bad_override)
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 422
    assert "error" in res.get_json()


def test_predict_flags_ood_and_preset5_hit_and_run(client):
    # Sub-escape + out-of-range mass + out-of-band density
    res = client.post("/api/predict", json={
        "target_mass_me": 9.5,
        "mass_ratio": 0.5,
        "target_density": 2250,
        "projectile_density": 4800,
        "impact_velocity_kms": 1.0,
        "impact_angle_deg": 20,
    })
    assert res.status_code == 200
    warnings_text = " ".join(res.get_json()["warnings"])
    assert "escape velocity" in warnings_text
    assert "outside the training range" in warnings_text
    assert "material bands" in warnings_text

    # Preset 5 (Icy dwarf-planet) must predict Hit-and-Run honestly with >= 50% confidence
    res5 = client.post("/api/predict", json={
        "target_mass_me": 0.0022,
        "mass_ratio": 0.12,
        "target_density": 1900,
        "projectile_density": 1700,
        "impact_velocity_kms": 1.5,
        "impact_angle_deg": 45,
    })
    assert res5.status_code == 200
    d5 = res5.get_json()
    assert d5["prediction"] == "Hit-and-Run"
    assert d5["raw_prediction"] == "Hit-and-Run"
    assert d5["confidence"] >= 0.50
    assert d5["probabilities"]["Hit-and-Run"] == pytest.approx(d5["confidence"])
    assert not any("Boundary notice" in w for w in d5["warnings"])

    # OOD stability at 150 km/s across b_crit boundary (v/v_esc >> 10)
    q_ref = collision_quantities(0.0022, 0.12, 1900.0, 1700.0, 1.0, 0.0)
    bc = float(q_ref["b_crit"])
    for db, expected_cls in [(-0.002, "Catastrophic Disruption"), (0.002, "Hit-and-Run")]:
        theta = float(np.degrees(np.arcsin(np.clip(bc + db, 0.0, 0.999))))
        res_ood = client.post("/api/predict", json={
            "target_mass_me": 0.0022,
            "mass_ratio": 0.12,
            "target_density": 1900,
            "projectile_density": 1700,
            "impact_velocity_kms": 150.0,
            "impact_angle_deg": theta,
        })
        assert res_ood.status_code == 200
        d_ood = res_ood.get_json()
        assert d_ood["prediction"] == expected_cls
        assert abs(d_ood["largest_remnant_fraction"] - d_ood["physics_remnant_fraction"]) < 0.06


def test_phase_space_endpoint_and_zero_dataset_disagreement(client):
    for body in [
        {"target_mass_me": 0.9, "mass_ratio": 0.12, "target_density": 5200, "projectile_density": 4500},
        {"target_mass_me": 0.0022, "mass_ratio": 0.12, "target_density": 1900, "projectile_density": 1700},
    ]:
        ps = client.post("/api/phase_space", json={**body, "v_max_ratio": 10.0})
        assert ps.status_code == 200
        res_json = ps.get_json()
        assert len(res_json["b_values"]) == 44
        assert len(res_json["v_ratios"]) == 32
        assert len(res_json["grid"]) == 32 and len(res_json["grid"][0]) == 44
        assert 0.0 < res_json["b_crit"] < 1.0
        assert res_json["v_esc_kms"] > 0.0

        # Verify zero spurious Partial Erosion islands well below the 0.95 merger threshold (Q/Q* < 0.085)
        bb, vv = np.meshgrid(res_json["b_values"], res_json["v_ratios"])
        q_grid = collision_quantities(
            body["target_mass_me"], body["mass_ratio"],
            body["target_density"], body["projectile_density"],
            vv.ravel() * res_json["v_esc_kms"],
            np.degrees(np.arcsin(bb.ravel())),
        )
        grid_cls = np.asarray(res_json["grid"]).ravel()
        low_q = q_grid["q_ratio"] < 0.085
        assert int(np.sum(grid_cls[low_q] == 1)) == 0

    bad_ps = client.post("/api/phase_space", json={
        "target_mass_me": True,
        "mass_ratio": 0.12,
        "target_density": 5200,
        "projectile_density": 4500,
    })
    assert bad_ps.status_code == 422

    # Vectorized check across all 40k rows of data/collisions.csv: 0.00% contradiction
    df = pd.read_csv(ROOT / "data" / "collisions.csv")
    out = web_app.predict_bundle(web_app.BUNDLE, build_features(df), include_quantiles=False)
    pred, rem = out["pred_idx"], out["remnant"]
    mismatch = (
        ((pred == 0) & (rem < 0.95))
        | ((pred == 1) & ((rem >= 0.95) | (rem < 0.5)))
        | ((pred == 2) & (rem >= 0.5))
    )
    assert int(mismatch.sum()) == 0


def test_resolve_port_allows_concurrent_localhost_instances():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        chosen = web_app._resolve_port("127.0.0.1", busy_port, allow_fallback=True, max_offsets=10)
        assert chosen != busy_port
        assert busy_port < chosen <= busy_port + 10

        with pytest.raises(SystemExit):
            web_app._resolve_port("127.0.0.1", busy_port, allow_fallback=False)


def test_metrics_exposes_complete_interactive_chart_vectors(client):
    res = client.get("/api/metrics")
    assert res.status_code == 200
    m = res.get_json()

    train_counts = m["dataset"]["train_class_counts"]
    assert len(train_counts) == 4
    assert sum(train_counts) == m["dataset"]["train"] == 32000

    imps = m["feature_importances"]
    assert len(imps) == 14
    assert [d["mean"] for d in imps] == sorted((d["mean"] for d in imps), reverse=True)
    assert all("std" in d and d["std"] >= 0.0 for d in imps)

    sc = m["regression_scatter"]
    assert sc["n_sample"] == len(sc["y_true"]) == len(sc["y_pred"]) == 1200
    assert len(sc["p10"]) == 1200 and len(sc["p90"]) == 1200
    assert len(sc["band_indices"]) >= 200
    assert all(0.0 <= lo <= yp <= hi <= 1.0 for lo, yp, hi in zip(sc["p10"], sc["y_pred"], sc["p90"]))
