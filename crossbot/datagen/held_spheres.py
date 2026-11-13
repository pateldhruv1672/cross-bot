"""Collision spheres for a HELD D00864 cup, sized to its measured outer profile, and upright helpers for cup carries.

Why: cuRobo's generic fit of the cup's 80 x 80 x 105 mm box, capped at the 16 attached-object slots, uses a few large
spheres (largest r ~68 mm, round-2 GPU check) that overhang the cup; once the attach frame was fixed (12df000) the held
cup really was checked and the slide under the spout (~12.7 mm above the cup top, minus the 5 mm world padding) became
unplannable (serve_v1). Here: an axis stack of spheres for the paper cone + a ring at the rim, chosen offline against the
measured profile (configs/assets/d00864.json geometry) to minimise overshoot with every surface point within 3 mm of the
union (the world padding PAD = 5 mm covers that gap). Pure numpy; cup frame = derived USD frame (z up, base at z = 0).
"""
from __future__ import annotations
import math
from typing import Dict, List, Sequence
import numpy as np

# chosen layout (search in docs section 8): 5 axis spheres z 18-68 mm + 11-sphere rim ring (rho 14 mm, centre radius
# bead - 14 mm + 3 mm, 8 mm below the brim)
LAYOUT = {"n_axis": 5, "z_lo": 0.018, "z_hi": 0.068, "n_ring": 11, "rho": 0.014, "ring_inset": 0.003, "ring_drop": 0.008}
UNCOVERED_BUDGET_M = 0.003          # < world PAD (5 mm)
# Default since round 6 (config generated with attached_object = 32): top ring of 16 + bottom ring of 10 + 4 axis spheres,
# overshoot top 3 / bottom 4 mm instead of 6 / 12 (docs section 8). LAYOUT (16) only if the planner has fewer slots.
LAYOUT_32 = {"n_axis": 4, "z_lo": 0.034, "z_hi": 0.066, "n_ring": 16, "rho": 0.012, "ring_inset": 0.003, "ring_drop": 0.009,
             "n_ring_bottom": 10, "rho_bottom": 0.012, "ring_bottom_inset": 0.002, "ring_bottom_z": 0.008}


LAYOUT_LENGTH_KEYS = ("z_lo", "z_hi", "rho", "ring_inset", "ring_drop", "rho_bottom", "ring_bottom_inset", "ring_bottom_z")
LID_LAYOUT_LENGTH_KEYS = ("r_skirt", "skirt_outer", "radial_over", "r_dome", "dome_radius", "r_centre", "top")


def scaled_layout(layout: Dict, scale: float, keys=LAYOUT_LENGTH_KEYS) -> Dict:
    """A sphere layout for a cup/lid uniformly scaled by `scale`: every length scales, counts stay (same 32 slots). The
    spheres are then generated from the SCALED measured profile (cup_spheres(scaled cfg, ...)), never reused from 1.00x;
    coverage is re-measured per size (tools/assets/cup_size_measure.py)."""
    return {k: (v * float(scale) if k in keys else v) for k, v in layout.items()}


# D00512 (candidate-unvalidated native cup): 30-sphere layout fitted to its MEASURED outer profile (tools/datagen/
# fit_d00512_layout.py grid search): uncovered max 1.69 mm (D00864 LAYOUT_32: 2.46 mm), overshoot top 3.0 / bottom 4.0 /
# radial 5.42 mm. LAYOUT_32 on D00512 would leave 3.26 mm uncovered (coverage loss), so it is not used for this cup.
LAYOUT_D00512_30 = {"n_axis": 4, "z_lo": 0.026, "z_hi": 0.066, "n_ring": 16, "rho": 0.012, "ring_inset": 0.003, "ring_drop": 0.009,
                    "n_ring_bottom": 10, "rho_bottom": 0.010, "ring_bottom_inset": 0.002, "ring_bottom_z": 0.006}


def layout_for_asset(cfg: Dict, slots: int) -> Dict:
    """Held-cup layout for this asset config and planner capacity (fails closed like layout_for_slots)."""
    if cfg.get("id") == "D00512":
        if slots < 30:
            raise ValueError(f"planner has {slots} attach slots; the D00512 profile model needs 30")
        return LAYOUT_D00512_30
    return layout_for_slots(slots)


def layout_for_slots(slots: int) -> Dict:
    """The densest profile layout that fits the planner's attached_object slots (fail closed below 16)."""
    n32 = LAYOUT_32["n_axis"] + LAYOUT_32["n_ring"] + LAYOUT_32["n_ring_bottom"]
    if slots >= n32:
        return LAYOUT_32
    if slots >= LAYOUT["n_axis"] + LAYOUT["n_ring"]:
        return LAYOUT
    raise ValueError(f"planner has {slots} attached-object slots; the held-cup model needs >= 16")


def _profile_outer(cfg: Dict, z):
    """Measured outer radius r(z) from a native asset's ray-cast profile (configs/assets/d00512.json interior.
    profile_mm_z_inner_r_outer_r), closed at the base (bottom_d/2) and the brim (top_d/2); piecewise linear."""
    c = cfg["cup"]; P = np.asarray(cfg["interior"]["profile_mm_z_inner_r_outer_r"], float)
    zs = np.r_[0.0, P[:, 0] / 1000.0, c["h"]]; rs = np.r_[c["bottom_d"] / 2, P[:, 2] / 1000.0, c["top_d"] / 2]
    return np.interp(np.asarray(z, float), zs, rs)


def outer_radius(cfg: Dict, z):
    c = cfg["cup"]
    if "cone_k" not in c and "profile_mm_z_inner_r_outer_r" in cfg.get("interior", {}):
        return _profile_outer(cfg, z)
    g = cfg.get("geometry_outer", {})
    k, b = c["cone_k"], c["cone_b"]; z0, z1 = c["sleeve_z_m"]; st = c["sleeve_thickness_m"]
    wall_top = g.get("wall_top_z_m", 0.0972); bead = c["top_d"] / 2
    z = np.asarray(z, float); r = k * z + b + np.where((z >= z0) & (z <= z1), st, 0.0)
    return np.where(z >= wall_top, np.maximum(r, bead), r)


def cup_spheres(cfg: Dict, layout: Dict = LAYOUT) -> np.ndarray:
    """(N, 4) spheres [x, y, z, r] in the cup frame (axis at cfg interior axis_xy)."""
    c = cfg["cup"]; h = c["h"]; bead = c["top_d"] / 2; ax = cfg["interior"].get("axis_xy_m", [0.0, 0.0])
    zs = np.linspace(layout["z_lo"], layout["z_hi"], layout["n_axis"]); s = (layout["z_hi"] - layout["z_lo"]) / max(layout["n_axis"] - 1, 1)
    S = [(ax[0], ax[1], float(z), math.sqrt(float(outer_radius(cfg, z + s / 2)) ** 2 + (s / 2) ** 2)) for z in zs]
    rho = layout["rho"]; a = bead - rho + layout["ring_inset"]; zr = h - layout["ring_drop"]
    for k in range(layout["n_ring"]):
        t = 2 * math.pi * k / layout["n_ring"]; S.append((ax[0] + a * math.cos(t), ax[1] + a * math.sin(t), zr, rho))
    nb = layout.get("n_ring_bottom", 0)
    if nb:
        rb = layout["rho_bottom"]; ab = float(outer_radius(cfg, 0.0)) - rb + layout["ring_bottom_inset"]
        for k in range(nb):
            t = math.pi / nb + 2 * math.pi * k / nb; S.append((ax[0] + ab * math.cos(t), ax[1] + ab * math.sin(t), layout["ring_bottom_z"], rb))
    return np.array(S, float)


def surface_samples(cfg: Dict, nz: int = 141, na: int = 72) -> np.ndarray:
    c = cfg["cup"]; h = c["h"]; ax = np.r_[cfg["interior"].get("axis_xy_m", [0.0, 0.0]), 0.0]; P = []
    for z in np.linspace(0, h, nz):
        r = float(outer_radius(cfg, z)); P += [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, na, endpoint=False)]
    r0 = float(outer_radius(cfg, 0.0))
    for rr in np.linspace(0, r0, 8):
        P += [(rr * math.cos(t), rr * math.sin(t), 0.0) for t in np.linspace(0, 2 * math.pi, 36, endpoint=False)]
    for rr in np.linspace(c["top_d"] / 2 - 0.0025, c["top_d"] / 2, 4):
        P += [(rr * math.cos(t), rr * math.sin(t), h) for t in np.linspace(0, 2 * math.pi, na, endpoint=False)]
    return np.array(P) + ax


def cover_metrics(cfg: Dict, S: np.ndarray) -> Dict:
    """uncovered: how far surface points lie outside the sphere union; overshoot: how far spheres reach beyond the cup
    above the brim, below the base and radially (at the same height)."""
    S = np.asarray(S, float); P = surface_samples(cfg); c = cfg["cup"]; h = c["h"]; ax = np.asarray(cfg["interior"].get("axis_xy_m", [0.0, 0.0]))
    d = np.linalg.norm(P[:, None, :] - S[None, :, :3], axis=2) - S[None, :, 3]; out = np.maximum(d.min(1), 0.0)
    rad = 0.0
    for x, y, z, r in S:
        zz = np.linspace(max(0.0, z - r), min(h, z + r), 25); half = np.sqrt(np.maximum(r * r - (zz - z) ** 2, 0.0))
        rad = max(rad, float(np.max(np.hypot(x - ax[0], y - ax[1]) + half - outer_radius(cfg, zz))))
    return {"n": int(len(S)), "uncovered_max_m": float(out.max()), "uncovered_p99_m": float(np.percentile(out, 99)),
            "over_top_m": float(np.max(S[:, 2] + S[:, 3]) - h), "over_bottom_m": float(-np.min(S[:, 2] - S[:, 3])), "over_radial_m": rad}


def quat_to_R(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def spheres_world(S_cup: np.ndarray, cup_pos, cup_quat) -> List[List[float]]:
    R = quat_to_R(cup_quat); p = np.asarray(cup_pos, float)
    return [[*(R @ s[:3] + p).tolist(), float(s[3])] for s in np.asarray(S_cup, float)]


# ---- upright --------------------------------------------------------------------------------------------------------
UPRIGHT_MAX_DEG = 15.0      # planned carry: cup axis within 15 deg of vertical (full cup brim reached at ~15.8 deg)
TILT_ABORT_DEG = 20.0       # runtime: stop the attempt if the held cup tilts beyond this


def up_axis_in_tool(tcp_quat, obj_quat) -> List[float]:
    """The object's +z axis expressed in the tool frame (constant while rigidly held)."""
    return (quat_to_R(tcp_quat).T @ quat_to_R(obj_quat)[:, 2]).tolist()


def tilt_deg_from_tool(tool_quat, axis_tool) -> float:
    v = quat_to_R(tool_quat) @ np.asarray(axis_tool, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(v[2] / max(np.linalg.norm(v), 1e-12))))))


def max_tilt_deg(tool_quats: Sequence, axis_tool) -> float:
    return max((tilt_deg_from_tool(q, axis_tool) for q in tool_quats), default=0.0)


class TiltAbort(RuntimeError):
    pass


class TiltGuard:
    """Runtime guard on the measured object pose while it is held."""
    def __init__(self, limit_deg: float = TILT_ABORT_DEG):
        self.limit = float(limit_deg); self.active = False; self.max_seen = 0.0

    def check(self, obj_quat, phase: str = ""):
        if not self.active:
            return
        t = math.degrees(math.acos(max(-1.0, min(1.0, float(quat_to_R(obj_quat)[2, 2])))))
        self.max_seen = max(self.max_seen, t)
        if t > self.limit:
            raise TiltAbort(f"held cup tilted {t:.1f} deg > {self.limit:.0f} deg (phase {phase})")


# ---- D00864 lid (round 6): explicit 32-sphere model fitted to the derived lid mesh (D00864_lid.usd, lid-base frame z up:
# skirt r <= 41 mm for z 0-8 mm, dome r <= 35 mm up to 18.1 mm). 22 spheres r 9 mm around the skirt (2 mm radial
# overshoot, none below the lid base), 9 spheres r 7 mm on the dome at radius 20 mm, 1 centre sphere r 9 mm.
# Coverage vs mesh (every 4th vertex): skirt outer/bottom uncovered <= 3.53 mm (the sharp bottom corner), dome side
# covered, top <= 3.81 mm; overshoot below the base 0 mm. Replaces cuRobo's auto box fit (8-9 spheres) whose overshoot
# below the lid made the align over the cup unplannable.
LID_LAYOUT = {"n_skirt": 22, "r_skirt": 0.009, "skirt_outer": 0.041, "radial_over": 0.002,
              "n_dome": 9, "r_dome": 0.007, "dome_radius": 0.020, "r_centre": 0.009, "top": 0.0181}


def lid_spheres(base_z: float, layout: Dict = None) -> np.ndarray:
    """Lid spheres (x, y, z, r) in the lid BODY frame; the lid base (skirt bottom) sits at z = base_z."""
    L = layout or LID_LAYOUT; S = []
    ra = L["skirt_outer"] - L["r_skirt"] + L["radial_over"]
    for k in range(L["n_skirt"]):
        a = 2 * math.pi * k / L["n_skirt"]; S.append([ra * math.cos(a), ra * math.sin(a), base_z + L["r_skirt"], L["r_skirt"]])
    for k in range(L["n_dome"]):
        a = 2 * math.pi * (k + 0.5) / L["n_dome"]; S.append([L["dome_radius"] * math.cos(a), L["dome_radius"] * math.sin(a), base_z + L["top"] - L["r_dome"], L["r_dome"]])
    S.append([0.0, 0.0, base_z + L["top"] - L["r_centre"], L["r_centre"]])
    return np.asarray(S, float)



def lid_base_point(pos, quat, base_z: float) -> np.ndarray:
    """World position of the lid base centre (skirt bottom on the lid axis) for a lid body pose."""
    return np.asarray(pos, float) + quat_to_R(quat) @ np.array([0.0, 0.0, base_z])


class AccelMonitor:
    """Measured acceleration of the held cup from its simulated position (second difference at the sample rate, plus a
    5-sample moving average). The spill proxy's acceleration budget is only valid for a run whose smoothed horizontal
    peak stays within it; the result is reported, never used to relax a criterion."""
    def __init__(self, budget: float, window: int = 5):
        self.budget = float(budget); self.window = int(window); self.buf = []; self.hist = []
        self.peak_raw = 0.0; self.peak_smooth = 0.0; self.peak_3d = 0.0; self.phase_at_peak = None; self.n = 0

    def reset_segment(self):
        self.buf = []; self.hist = []

    def update(self, t: float, pos, phase: str = ""):
        self.buf.append((float(t), np.asarray(pos, float)))
        if len(self.buf) > 3:
            self.buf.pop(0)
        if len(self.buf) < 3:
            return
        (t0, p0), (t1, p1), (t2, p2) = self.buf
        if (t1 - t0) <= 0 or (t2 - t1) <= 0 or abs((t2 - t1) - (t1 - t0)) > 1e-6 + 0.25 * (t1 - t0):
            self.buf = self.buf[-1:]; self.hist = []; return          # gap (guard was off): restart, never bridge
        dt = 0.5 * (t2 - t0); a = (p2 - 2 * p1 + p0) / (dt * dt); ah = float(np.hypot(a[0], a[1])); self.n += 1
        self.peak_raw = max(self.peak_raw, ah); self.peak_3d = max(self.peak_3d, float(np.linalg.norm(a)))
        self.hist.append(a[:2])
        if len(self.hist) > self.window:
            self.hist.pop(0)
        if len(self.hist) == self.window:
            sm = float(np.linalg.norm(np.mean(self.hist, axis=0)))
            if sm > self.peak_smooth:
                self.peak_smooth = sm; self.phase_at_peak = phase

    def summary(self) -> dict:
        return {"budget_mps2": self.budget, "peak_horizontal_smoothed_mps2": round(self.peak_smooth, 3), "peak_horizontal_raw_mps2": round(self.peak_raw, 3),
                "peak_3d_raw_mps2": round(self.peak_3d, 3), "phase_at_peak": self.phase_at_peak, "samples": self.n,
                "spill_proxy_budget_valid": (self.n > 0 and self.peak_smooth <= self.budget) if self.n else None,
                "label": "measured from simulated cup pose at 60 Hz; spill proxy only, not spill-safe"}
