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
    i = cfg["interior"]
    if "cone_k" not in i and "profile_mm_z_inner_r_outer_r" in i:       # native asset: measured inner profile (D00512)
        P = np.asarray(i["profile_mm_z_inner_r_outer_r"], float)
        return np.interp(np.asarray(z, float), P[:, 0] / 1000.0, P[:, 1] / 1000.0)
    return i["cone_k"] * np.asarray(z) + i["cone_b"] - i["wall_thickness_m"]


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


# ---- spill PROXY limits (quasi-static; NOT spill-safe: no fluid, no sloshing) ---------------------------------------
G = 9.81
CARRY_ACCEL_MAX = 0.5        # m/s^2: held carries are time-scaled to this (crossbot.datagen.lid.CARRY_LIMITS)
SPILL_MARGIN_DEG = 3.0       # stated margin between the planned tilt limit and (proxy - acceleration tilt)
ABORT_MARGIN_DEG = 1.0       # the runtime abort fires at least this far below (proxy - acceleration tilt)
EMPTY_PLAN_DEG, EMPTY_ABORT_DEG = 15.0, 20.0   # no liquid: orientation sanity only


def brim_proxy_deg(cfg, fraction: float):
    """Quasi-static tilt at which the free surface reaches the brim: atan(headspace / inner brim radius). The surface
    pivots about the axis, so tilting by t raises it at the rim by r tan(t). None = no liquid."""
    if fraction is None or fraction <= 0.0:
        return None
    i = cfg["interior"]; level = level_for_fraction(cfg, fraction); r = float(_rin(cfg, i["brim_z_m"]))
    return math.degrees(math.atan2(i["brim_z_m"] - level, r))


def accel_tilt_deg(a: float = CARRY_ACCEL_MAX) -> float:
    """Free-surface tilt of a liquid under horizontal acceleration a (quasi-static): atan(a / g); 0.5 m/s^2 -> 2.9 deg."""
    return math.degrees(math.atan2(a, G))


def spill_limits(cfg, fraction: float, a_max: float = CARRY_ACCEL_MAX, margin_deg: float = SPILL_MARGIN_DEG) -> dict:
    """Planned held-path tilt limit and runtime abort for the current fill: plan <= proxy - accel - margin,
    abort <= proxy - accel - ABORT_MARGIN_DEG (so it fires before the proxy is reached even at a_max), both capped by the
    empty-cup orientation limits. Full D00864 (10 mm headspace): proxy 15.4, accel 2.9 -> plan 9.5, abort 11.5 deg."""
    p = brim_proxy_deg(cfg, fraction); acc = accel_tilt_deg(a_max)
    if p is None:
        return {"proxy_deg": None, "accel_tilt_deg": acc, "plan_max_deg": EMPTY_PLAN_DEG, "abort_deg": EMPTY_ABORT_DEG, "label": "empty: orientation only"}
    plan = min(EMPTY_PLAN_DEG, p - acc - margin_deg); abort = min(EMPTY_ABORT_DEG, p - acc - ABORT_MARGIN_DEG)
    return {"proxy_deg": p, "accel_tilt_deg": acc, "plan_max_deg": max(plan, 0.0), "abort_deg": max(abort, 0.0),
            "label": "quasi-static brim PROXY with acceleration budget; not spill-safe"}
