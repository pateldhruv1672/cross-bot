"""Quasi-static liquid payload of the D00864 open cup as a function of fill fraction.

Same model as tools/assets/d00864_derive.py (which bakes the empty/half/full USD variants): interior = measured paper cone
minus the assumed wall, liquid density from the asset config, the liquid is a rigid solid of revolution added to the cup
rigid body (no fluid simulation, no sloshing, no spilling). Used at run time for the brew-time fill change: the payload
mass/COM/inertia and the visible level follow the fraction while the machine brews.
"""
from __future__ import annotations
import math
from typing import Dict, Optional
import numpy as np

LEVEL_STEPS = 20          # visual level meshes baked into the "dynamic" variant: fractions 0.05, 0.10, ... 1.00


def _rin(cfg, z):
    i = cfg["interior"]; return i["cone_k"] * np.asarray(z) + i["cone_b"] - i["wall_thickness_m"]


def volume_to(cfg, h, n=4000) -> float:
    i = cfg["interior"]; z = np.linspace(i["floor_z_m"], h, n); y = math.pi * _rin(cfg, z) ** 2
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(z)))


def level_for_fraction(cfg, fraction: float) -> float:
    """Liquid level (cup frame z) holding `fraction` of the usable full volume, solved on the tapered profile."""
    i = cfg["interior"]; f = float(np.clip(fraction, 0.0, 1.0))
    if f <= 0.0:
        return i["floor_z_m"]
    target = f * volume_to(cfg, i["full_level_z_m"]); lo, hi = i["floor_z_m"], i["full_level_z_m"]
    for _ in range(60):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if volume_to(cfg, mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def liquid_props(cfg, level: float, n: int = 2000):
    i = cfg["interior"]; rho = float(cfg["liquid_density_kg_m3"])
    z = np.linspace(i["floor_z_m"], level, n); r = _rin(cfg, z); dz = np.diff(z); zm = (z[1:] + z[:-1]) / 2; rm = (r[1:] + r[:-1]) / 2
    dm = rho * math.pi * rm ** 2 * dz; m = float(dm.sum())
    if m <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3)), 0.0
    zc = float((dm * zm).sum() / m)
    izz = float((0.5 * dm * rm ** 2).sum()); ixx = float((dm * (rm ** 2 / 4 + (zm - zc) ** 2)).sum())
    c = i["axis_xy_m"]
    return m, np.array([c[0], c[1], zc]), np.diag([ixx, ixx, izz]), m / rho


def payload(cfg, fraction: float) -> Dict:
    """Cup shell + liquid at `fraction`: mass, COM, inertia about the COM (3x3), principal moments, level, volume."""
    s = cfg["cup_shell"]; ms, cs, Is = float(s["mass_kg"]), np.array(s["com_m"], float), np.array(s["inertia_about_com"], float)
    f = float(np.clip(fraction, 0.0, 1.0)); level = level_for_fraction(cfg, f)
    ml, cl, Il, vol = liquid_props(cfg, level) if f > 0 else (0.0, np.zeros(3), np.zeros((3, 3)), 0.0)
    m = ms + ml; com = (ms * cs + ml * cl) / m; I = np.zeros((3, 3))
    for mi, ci, Ii in ((ms, cs, Is), (ml, cl, Il)):
        if mi <= 0:
            continue
        d = ci - com; I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    w, R = np.linalg.eigh(I)
    return {"fraction": f, "volume_ml": vol * 1e6, "liquid_mass_kg": ml, "level_z_m": level if f > 0 else None,
            "mass_kg": m, "com_m": com.tolist(), "inertia_about_com": I.tolist(), "principal_inertia": w.tolist(), "principal_axes": R.tolist(),
            "headspace_below_brim_m": (cfg["interior"]["brim_z_m"] - level) if f > 0 else None}


def visual_level_index(fraction: float, steps: int = LEVEL_STEPS) -> Optional[int]:
    """Index of the baked level mesh to show (largest level not above `fraction`); None = no liquid visible."""
    k = int(math.floor(float(fraction) * steps + 1e-9))
    return None if k <= 0 else min(k, steps) - 1


def brew_fraction(t_since_start: float, brew_duration: float, target: float) -> float:
    """Fill fraction during a brew: linear in brew progress (the station model has no flow profile), clamped."""
    if brew_duration <= 0:
        return float(target)
    return float(np.clip(t_since_start / brew_duration, 0.0, 1.0) * target)


def cup_under_spout(cup_pos, cup_tilt_deg: float, spout_xy, spout_z_base: float, xy_tol: float = 0.015, z_tol: float = 0.010,
                    tilt_tol_deg: float = 5.0) -> bool:
    """Coffee only reaches the cup if it stands upright under the outlet (privileged cup pose; else the brew is lost)."""
    p = np.asarray(cup_pos, float)
    return bool(np.linalg.norm(p[:2] - np.asarray(spout_xy, float)) <= xy_tol and abs(p[2] - spout_z_base) <= z_tol and cup_tilt_deg <= tilt_tol_deg)
