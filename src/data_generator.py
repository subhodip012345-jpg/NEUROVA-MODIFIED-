"""Generate a labelled synthetic dataset of planetary collisions.

Run:  python src/data_generator.py --n 40000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from physics import CLASSES, collision_quantities, outcome, C_STAR_NOMINAL, HR_VELOCITY_NOMINAL

ROOT = Path(__file__).resolve().parents[1]


def _sample_density(rng, n):
    """Mixture of icy / rocky / iron-rich bodies (kg/m^3)."""
    pop = rng.choice(3, size=n, p=[0.2, 0.5, 0.3])
    lo = np.array([800.0, 2500.0, 5000.0])[pop]
    hi = np.array([2000.0, 4500.0, 7800.0])[pop]
    return rng.uniform(lo, hi)


def _sample_angle(rng, n):
    """Mixture: realistic sin(2*theta) law, uniform, and near head-on impacts.

    The mixture keeps the classes reasonably balanced while still covering the
    whole 0-90 degree range.
    """
    realistic = 0.5 * np.degrees(np.arccos(1.0 - 2.0 * rng.random(n)))
    uniform = rng.uniform(0.0, 90.0, n)
    head_on = rng.uniform(0.0, 35.0, n)
    pick = rng.random(n)
    return np.where(pick < 0.35, realistic, np.where(pick < 0.60, uniform, head_on))


def generate(n: int = 40000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    target_mass = 10 ** rng.uniform(np.log10(0.001), np.log10(5.0), n)   # Earth masses
    mass_ratio = 10 ** rng.uniform(np.log10(0.01), 0.0, n)               # projectile/target
    rho_t = _sample_density(rng, n)
    rho_p = _sample_density(rng, n)
    theta = _sample_angle(rng, n)

    # draw v / v_esc, then convert to km/s so that no collision is unbound-slow
    q0 = collision_quantities(target_mass, mass_ratio, rho_t, rho_p, 1.0, theta)
    v_ratio = 10 ** rng.uniform(0.0, 1.0, n)                             # 1 .. 10 v_esc
    v_kms = v_ratio * q0["v_esc"] / 1e3

    # physical + measurement uncertainty -> labels are not a perfectly sharp function
    c_star = C_STAR_NOMINAL * rng.lognormal(0.0, 0.15, n)
    hr_velocity = rng.normal(HR_VELOCITY_NOMINAL, 0.15, n)
    frac_noise = rng.normal(0.0, 0.025, n)

    q = collision_quantities(target_mass, mass_ratio, rho_t, rho_p, v_kms, theta, c_star=c_star)
    label, frac = outcome(q, hr_velocity=hr_velocity, frac_noise=frac_noise)

    df = pd.DataFrame({
        "target_mass_me": target_mass,
        "mass_ratio": mass_ratio,
        "target_density": rho_t,
        "projectile_density": rho_p,
        "impact_velocity_kms": v_kms,
        "impact_angle_deg": theta,
        "outcome": label,
        "outcome_name": [CLASSES[i] for i in label],
        "largest_remnant_fraction": frac,
    })
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    data = generate(args.n, args.seed)
    data.to_csv(out / "collisions.csv", index=False)
    print(f"Saved {len(data):,} rows to {out / 'collisions.csv'}")
    print(data["outcome_name"].value_counts(normalize=True).round(3))
