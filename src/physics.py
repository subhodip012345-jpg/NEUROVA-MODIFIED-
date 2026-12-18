"""Simplified planetary-collision physics.

The scaling laws here are a *simplified* version of the ideas in
Leinhardt & Stewart (2012) and Genda et al. (2012): catastrophic-disruption
threshold Q*_RD, interacting-mass fraction for oblique impacts, and the
largest-remnant mass law. They are used to (a) generate a labelled synthetic
dataset (no public labelled catalogue of planetary collisions exists) and
(b) provide a nominal physics reference to compare the ML model against.

Replace the CSV produced by ``data_generator.py`` with SPH-simulation results
if you have them; the rest of the pipeline does not change.
"""
from __future__ import annotations

import numpy as np

G = 6.674e-11            # m^3 kg^-1 s^-2
M_EARTH = 5.972e24       # kg
R_EARTH = 6.371e6        # m
RHO_REF = 1000.0         # kg/m^3, reference density in the Q*_RD law
MU_BAR = 0.36            # velocity-exponent material constant
C_STAR_NOMINAL = 1.9     # strength constant (uncertain by ~ +/- 15 %)
HR_VELOCITY_NOMINAL = 1.4  # v/v_esc above which a grazing impact is hit-and-run

CLASSES = [
    "Perfect Merger",
    "Partial Erosion",
    "Catastrophic Disruption",
    "Hit-and-Run",
]


def body_radius(mass_kg, density):
    """Radius of a uniform-density sphere (no self-compression)."""
    return (3.0 * np.asarray(mass_kg) / (4.0 * np.pi * np.asarray(density))) ** (1.0 / 3.0)


def collision_quantities(m_target_me, mass_ratio, rho_t, rho_p, v_kms, theta_deg,
                         c_star=C_STAR_NOMINAL):
    """Derived physical quantities for a collision (vectorised).

    Parameters
    ----------
    m_target_me : target mass in Earth masses
    mass_ratio  : projectile / target mass (0 < gamma <= 1)
    rho_t, rho_p: bulk densities in kg/m^3
    v_kms       : impact velocity in km/s
    theta_deg   : impact angle, 0 = head-on, 90 = fully grazing
    """
    m_t = np.asarray(m_target_me, dtype=float) * M_EARTH
    gamma = np.asarray(mass_ratio, dtype=float)
    m_p = gamma * m_t
    m_tot = m_t + m_p

    r_t = body_radius(m_t, rho_t)
    r_p = body_radius(m_p, rho_p)
    v = np.asarray(v_kms, dtype=float) * 1e3
    b = np.sin(np.radians(np.asarray(theta_deg, dtype=float)))

    v_esc = np.sqrt(2.0 * G * m_tot / (r_t + r_p))

    # interacting fraction of the projectile (oblique impacts)
    ell = (r_t + r_p) * (1.0 - b)
    alpha = np.where(ell < 2.0 * r_p,
                     (3.0 * r_p * ell ** 2 - ell ** 3) / (4.0 * r_p ** 3),
                     1.0)
    alpha = np.clip(alpha, 1e-6, 1.0)

    mu = m_t * m_p / m_tot
    mu_alpha = alpha * m_p * m_t / (alpha * m_p + m_t)

    q_r = 0.5 * mu * v ** 2 / m_tot                                   # J/kg
    r_c1 = (3.0 * m_tot / (4.0 * np.pi * RHO_REF)) ** (1.0 / 3.0)
    q_star_g1 = c_star * 0.8 * np.pi * RHO_REF * G * r_c1 ** 2
    q_star = q_star_g1 * (mu / mu_alpha) ** (2.0 - 1.5 * MU_BAR)
    q_ratio = q_r / q_star

    return {
        "m_target": m_t, "m_projectile": m_p, "m_total": m_tot,
        "r_target": r_t, "r_projectile": r_p,
        "v_esc": v_esc, "v_ratio": v / v_esc,
        "impact_parameter": b, "b_crit": r_t / (r_t + r_p),
        "alpha": alpha, "q_r": q_r, "q_star": q_star, "q_ratio": q_ratio,
        "target_mass_fraction": m_t / m_tot,
    }


def remnant_fraction(q_ratio):
    """Largest-remnant mass / total mass for a non-hit-and-run impact."""
    q = np.clip(np.asarray(q_ratio, dtype=float), 1e-12, None)
    return np.where(
        q < 1.0, 1.0 - 0.5 * q,
        np.where(q < 1.8, 0.5 - 0.4 * (q - 1.0) / 0.8, 0.1 * (q / 1.8) ** -1.5),
    )


def outcome(quantities, hr_velocity=HR_VELOCITY_NOMINAL, frac_noise=0.0):
    """Return (class_index, largest_remnant_fraction) from derived quantities."""
    q = quantities
    hit_and_run = (q["impact_parameter"] > q["b_crit"]) & (q["v_ratio"] > hr_velocity)

    frac = remnant_fraction(q["q_ratio"]) + frac_noise
    hr_frac = q["target_mass_fraction"] * (1.0 - 0.25 * np.minimum(q["q_ratio"], 1.0))
    frac = np.clip(np.where(hit_and_run, hr_frac, frac), 0.0, 1.0)

    label = np.where(hit_and_run, 3,
                     np.where(frac >= 0.95, 0, np.where(frac >= 0.5, 1, 2)))
    return label.astype(int), frac
