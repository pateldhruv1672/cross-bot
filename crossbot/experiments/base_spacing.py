"""Bimanual base-spacing ablation helpers (issue #27): variant setups, station fingerprint, geometric screening,
frame mapping for the cuRobo check, frozen held-out scenes, statistics.

Pure Python + NumPy (+ PyYAML). Nothing here starts a simulator or runs trials.
"""
from __future__ import annotations

import copy, hashlib, json, math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "experiments" / "base_spacing.yaml"            # v1 (issue #27, levels 0.70/0.85/1.00), kept unchanged
CONFIG_V2 = ROOT / "configs" / "experiments" / "base_spacing_v2.yaml"      # v2 (Dhruv 13:19 / 18:06 PT 2026-11-12): 0.90-1.05 m


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path: Path = CONFIG) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def load_setup(root: Path = ROOT) -> Dict[str, Any]:
    """setup.json, or the file named by CROSSBOT_SETUP (a materialized variant). Consumers that adopt this loader
    (scene.py, curobo_service, randomize, make_dual_urdf) can run any spacing level without code changes."""
    import os
    p = os.environ.get("CROSSBOT_SETUP")
    return json.loads(Path(p if p else Path(root) / "setup.json").read_text())


def separation(setup: Dict[str, Any]) -> float:
    a, b = (np.array(setup["arms"][s]["base_xy"], float) for s in ("left", "right"))
    return float(np.linalg.norm(a - b))


def station_fingerprint(root: Path = ROOT, setup: Optional[Dict] = None, layout: Optional[Dict] = None) -> Dict[str, str]:
    setup = setup if setup is not None else json.loads((Path(root) / "setup.json").read_text())
    layout = layout if layout is not None else yaml.safe_load((Path(root) / "envs/coffee_lab/layout.yaml").read_text())
    keep = {k: setup[k] for k in ("table", "arms", "cameras", "bird_eye_stand") if k in setup}
    st = layout.get("xarm_station", {})
    h = hashlib.sha256(json.dumps({"setup": keep, "station": st}, sort_keys=True, default=str).encode()).hexdigest()
    return {"sha256": h[:16], "separation_m": f"{separation(setup):.3f}"}


def variant_setup(setup: Dict[str, Any], sep_m: float, cap_m: float = 1.0, experiment_id: str = "base_spacing_v1") -> Dict[str, Any]:
    """Move both bases symmetrically along x about their midpoint so their horizontal distance is sep_m.
    y, yaw, pedestal height and everything else are unchanged (controls)."""
    if sep_m <= 0 or sep_m > cap_m + 1e-9:
        raise ValueError(f"separation {sep_m} m outside (0, {cap_m}] m")
    out = copy.deepcopy(setup)
    L, Rr = (np.array(setup["arms"][s]["base_xy"], float) for s in ("left", "right"))
    if abs(L[1] - Rr[1]) > 1e-6:
        raise ValueError("bases are not at the same y; the symmetric-x parameterization assumes a common back-edge line")
    mid = (L + Rr) / 2
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        a = out["arms"][side]
        a["base_xy"] = [round(float(mid[0] + sgn * sep_m / 2), 6), round(float(mid[1]), 6)]
        a["source"] = (f"DERIVED for base_spacing ablation: separation {sep_m:.3f} m, symmetric about x={mid[0]:.3f}; "
                       f"y/yaw unchanged. Original: {setup['arms'][side].get('source', '')}")
    out["experiment"] = {"id": experiment_id, "base_separation_m": sep_m, "derived_from": station_fingerprint(setup=setup, layout={"xarm_station": {}})["sha256"]}
    return out


# ------------------------------------------------------------------ v2 (0.90 / 0.95 / 1.00 / 1.05 m) ----------------
def variant_from_gap(setup: Dict[str, Any], total_gap_m: float, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """v2: total base-to-base gap `total_gap_m` (one of the pre-registered levels), each base moved outward by half the
    increase over the baseline, symmetric about the fixed midpoint along the line joining the base origins (= station x:
    the bases share y). Refuses unregistered levels, closer gaps and anything above the approved simulation cap."""
    iv = cfg["independent_variable"]; base = float(iv["baseline_m"])
    if not any(abs(total_gap_m - float(l)) < 1e-9 for l in iv["levels"]):
        raise ValueError(f"{total_gap_m} m is not a pre-registered level {iv['levels']}")
    if abs(separation(setup) - base) > 1e-6:
        raise ValueError(f"setup separation {separation(setup):.4f} m != registered baseline {base} m: the station changed; re-register")
    if total_gap_m < base - 1e-9:
        raise ValueError("closer-than-baseline gaps are not part of this ablation")
    out = variant_setup(setup, total_gap_m, float(iv["max_allowed_m"]), experiment_id=cfg["id"])
    shift = (total_gap_m - base) / 2
    out["experiment"].update({"total_gap_m": total_gap_m, "baseline_gap_m": base, "total_gap_delta_m": round(total_gap_m - base, 6),
                              "outward_shift_per_base_m": round(shift, 6), "approval": iv["approval"]["source"],
                              "frame": "station frame (scene.py): origin on the floor under the table centre, +y towards the arms; bases share y"})
    return out


def support_check(setup: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """G1a + G1b. G1a (side_edge_screen_ok): the old fixed-baseline screening rectangle (axis-aligned plate centred on the
    base origin) keeps >= min_side_edge_margin_m from the table SIDE edges. It says nothing about the back edge of the real
    asymmetric plate, the casting overhang, fastening or the 8 mm plate height: those are G1b (mount_support_status, from the
    config; only "verified" counts). `ok` = complete support = G1a AND G1b verified (so it is False while G1b is pending)."""
    S = cfg["checks"]["support"]; pw, pd = S["mount_plate_m"]; tw, td = setup["table"]["size"][:2]; rows = {}; side_ok = True
    for side in ("left", "right"):
        x, y = setup["arms"][side]["base_xy"]
        mx = tw / 2 - (abs(x) + pw / 2); my = td / 2 - (abs(y) + pd / 2)
        good = mx >= S["min_side_edge_margin_m"] - 1e-9
        rows[side] = {"side_edge_margin_m": round(mx, 4), "side_edge_screen_ok": good,
                      "back_edge_margin_screening_model_m": round(my, 4),
                      "back_edge_note": "screening rectangle only (symmetric, centred); the real plate is asymmetric (63/73 mm) and its back-edge relation is G1b"}
        side_ok &= good
    ms = (S.get("mount_support") or {}); status = ms.get("status", "pending")
    return {"side_edge_screen_ok": side_ok, "mount_support_status": status, "ok": bool(side_ok and status == "verified"),
            "per_base": rows, "mount_support_unconfirmed": ms.get("unconfirmed"), "mount_model_gap": ms.get("model_gap"),
            "casting_overhang_71": S["casting_overhang_note"]}


def pilot_clearance(cfg: Dict[str, Any], offline: Dict[str, Any], g5: Optional[Dict[str, Any]] = None,
                    coordinator_go: bool = False) -> Dict[str, Any]:
    """Whether any pilot level may be launched. Needs: G1b mount support VERIFIED, every offline G1a/G2/G3/G4 cell passing,
    G5 (cuRobo) evidence passing for the level, and an explicit coordinator go. Any missing item is a blocker; nothing is
    inferred from offline feasibility alone."""
    blockers = []
    ms = (cfg["checks"]["support"].get("mount_support") or {}).get("status", "pending")
    if ms != "verified":
        blockers.append(f"G1b mount support/alignment {ms}: real plate tab direction/translation/back-edge offset, fastening and 8 mm height unresolved")
    for lv, L in (offline.get("levels") or {}).items():
        for r in L.get("layouts", []):
            bad = [g for g, ok in (("G2", r.get("collision", {}).get("ok")), ("G3", r.get("screen_pass")), ("G4", r.get("ik_all_required_ok"))) if not ok]
            if bad:
                blockers.append(f"{lv} {r.get('layout')}: {','.join(bad)} not passed")
        sup = L.get("support", {})
        if not sup.get("side_edge_screen_ok", sup.get("ok")):
            blockers.append(f"{lv}: G1a side-edge screen not passed")
    if not g5:
        blockers.append("G5 cuRobo stage 2 not run")
    else:
        blockers += [f"G5 {lv} failed" for lv, ok in g5.items() if not ok]
    if not coordinator_go:
        blockers.append("no coordinator go-ahead")
    return {"cleared": not blockers, "blockers": blockers}


def _poly_disc_dist(poly: np.ndarray, p) -> float:
    """Distance from point p to a convex polygon (0 inside)."""
    p = np.asarray(p, float)[:2]; P = np.asarray(poly, float)
    c = P.mean(0); ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]); P = P[np.argsort(ang)]
    inside = True; best = 1e9
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; e = b - a
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
            inside = False
        t = np.clip(((p - a) @ e) / (e @ e), 0, 1); best = min(best, float(np.linalg.norm(p - (a + t * e))))
    return 0.0 if inside else best


def static_collision_check(setup: Dict[str, Any], geo: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Base keep-out discs vs the machine footprint (incl. drip tray, rotated layouts), the nominal tray and handover
    spot, and the bird-eye stand pole; mounting plates vs each other. Clearances are edge-to-edge (m)."""
    from crossbot.datagen import multitable as M
    C = cfg["checks"]["static_collision"]; r0 = C["base_keepout_radius_m"]; cn = M.machine_corners(geo); out = {}; problems = []
    hs = geo.get("handover_spot") or [0.0, 0.10]; tr = geo["tray_nominal"]
    stand = None
    try:
        import sys as _s; _s.path.insert(0, str(ROOT / "tools" / "envs")); import coffee_station as _cs
        stand = _cs.stand_pose(setup)["clamp_xy"]
    except Exception:
        stand = None
    for side in ("left", "right"):
        b = np.array(setup["arms"][side]["base_xy"], float)
        d = {"machine": round(_poly_disc_dist(cn, b) - r0, 4), "tray": round(float(np.linalg.norm(b - np.asarray(tr))) - r0 - C["tray_radius_m"], 4),
             "handover_spot": round(float(np.linalg.norm(b - np.asarray(hs[:2]))) - r0 - C["handover_radius_m"], 4)}
        if stand is not None:
            d["stand_pole"] = round(float(np.linalg.norm(b - np.asarray(stand))) - r0 - C["stand_pole_radius_m"], 4)
        out[side] = d
        problems += [f"{side} base vs {k}: {v * 1000:.0f} mm" for k, v in d.items() if v < C["min_clearance_m"]]
    pw = cfg["checks"]["support"]["mount_plate_m"][0]
    gap = abs(setup["arms"]["left"]["base_xy"][0] - setup["arms"]["right"]["base_xy"][0]) - pw
    out["plate_gap_m"] = round(gap, 4)
    if gap < 0:
        problems.append("mounting plates overlap")
    return {"ok": not problems, "problems": problems, "clearance_m": out}


def inter_arm_home_distance(setup: Dict[str, Any], chain=None) -> float:
    """Minimum distance between the two arms' link-origin polylines (link_base .. link_tcp) with both at HOME. A
    skeleton distance (no link radii): only a comparative indicator across gaps, not a collision check."""
    from crossbot.experiments import xarm7_kin as K
    c = chain or K.Chain(); q = [math.radians(v) for v in setup["home_joints_deg"]]
    _, A = c.fk(q, K.base_T(setup, "left"), frames=True); _, Bp = c.fk(q, K.base_T(setup, "right"), frames=True)
    return K.polyline_min_dist(A, Bp)


def v1_screen_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The v1 spherical screen reused unchanged with the v2 config's constants."""
    return {"screening": cfg["checks"]["reach_screen"], "roles": cfg["roles"]}


# ------------------------------------------------------------------ geometry -----------------------------------------
def _base_T(setup: Dict, side: str) -> np.ndarray:
    a = setup["arms"][side]; top = float(setup["table"]["top_height"])
    y = math.radians(float(a["yaw_deg"]))
    T = np.eye(4)
    T[:3, :3] = [[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]
    T[:3, 3] = [a["base_xy"][0], a["base_xy"][1], top + float(a.get("pedestal_height", 0.0))]
    return T


def station_targets(geo: Dict) -> Dict[str, List[float]]:
    """Task targets in the station frame from datagen's station_geometry() (machine features, tray, handover spot)."""
    f = geo["machine"]["features"]; top = geo["top"]
    t = {f"button_{k}": list(v) for k, v in f["buttons"].items()}
    t["cup_place"] = list(f["cup_place"])
    t["spout"] = list(f["spout"])
    hs = geo.get("handover_spot") or [0.0, 0.10]
    t["handover_spot"] = [hs[0], hs[1], top]
    t["tray"] = [geo["tray_nominal"][0], geo["tray_nominal"][1], top + 0.02]
    return t


def _rect_overlap_disc(c, half, yaw, p, r) -> bool:
    f = np.array([math.cos(yaw), math.sin(yaw)]); rt = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)])
    d = np.asarray(p, float)[:2] - np.asarray(c, float)
    return abs(float(d @ rt)) <= half[0] + r and abs(float(d @ f)) <= half[1] + r


def screen(setup: Dict, geo: Dict, cfg: Dict, roles: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Stage-1 geometric screening of one layout. Returns per-arm/target reach distances and layout validity.
    Reach is to the flange of a top-down pre-pose (TCP target + tcp_offset + approach_clearance above it)."""
    S = cfg["screening"]
    sh, reach, tcp, app, margin = S["shoulder_height_m"], S["reach_m"], S["tcp_offset_m"], S["approach_clearance_m"], S["reach_margin_m"]
    targets = station_targets(geo)
    bases = {s: _base_T(setup, s) for s in ("left", "right")}
    # roles: arm A = nearest the buttons
    bc = np.mean([v[:2] for k, v in targets.items() if k.startswith("button_")], axis=0)
    a_side = roles["arm_a"] if roles else min(bases, key=lambda s: float(np.linalg.norm(bases[s][:2, 3] - bc)))
    b_side = "right" if a_side == "left" else "left"
    need = {a_side: [], b_side: []}
    for name in targets:
        for role, side in (("arm_a", a_side), ("arm_b", b_side)):
            if any(name == r or (r == "buttons" and name.startswith("button_")) for r in cfg["roles"][role]):
                need[side].append(name)
    reach_tab: Dict[str, Dict[str, Any]] = {}
    for side, T in bases.items():
        shoulder = T[:3, 3] + np.array([0, 0, sh])
        row = {}
        for name, p in targets.items():
            flange = np.array(p, float) + np.array([0, 0, tcp + app])
            d = float(np.linalg.norm(flange - shoulder))
            row[name] = {"dist_m": round(d, 3), "verdict": "ok" if d <= reach - margin else ("marginal" if d <= reach else "out_of_reach"),
                         "required": name in need[side]}
        reach_tab[side] = row
    problems = []
    tw, td = geo["table_size"]
    pw, pd = S["base_plate_m"]
    for side, T in bases.items():
        x, y = T[0, 3], T[1, 3]
        if abs(x) + pw / 2 > tw / 2 + 1e-9 or abs(y) + pd / 2 > td / 2 + 1e-9:
            problems.append(f"{side} base plate leaves the table top")
    if abs(bases["left"][0, 3] - bases["right"][0, 3]) < pw:
        problems.append("base plates overlap")
    m = geo["machine"]; w, d, _ = m["dims"]
    mc = np.array(m["pos"]); myaw = math.radians(m["facing"])
    for side, T in bases.items():
        if _rect_overlap_disc(mc, [w / 2, d / 2], myaw, T[:2, 3], S["base_keepout_radius_m"]):
            problems.append(f"{side} base collides with the machine footprint")
        for name in ("handover_spot", "tray"):
            if np.linalg.norm(np.array(targets[name][:2]) - T[:2, 3]) < S["base_keepout_radius_m"] + (0.06 if name == "handover_spot" else 0.20):
                problems.append(f"{side} base overlaps the {name}")
    req_fail = [f"{s}:{n} {reach_tab[s][n]['verdict']} ({reach_tab[s][n]['dist_m']} m)" for s in reach_tab for n, v in reach_tab[s].items()
                if v["required"] and v["verdict"] == "out_of_reach"]
    req_marg = [f"{s}:{n} ({reach_tab[s][n]['dist_m']} m)" for s in reach_tab for n, v in reach_tab[s].items() if v["required"] and v["verdict"] == "marginal"]
    return {"separation_m": round(separation(setup), 3), "arm_a": a_side, "arm_b": b_side, "layout_valid": not problems,
            "layout_problems": problems, "required_out_of_reach": req_fail, "required_marginal": req_marg,
            "screen_pass": not problems and not req_fail, "reach": reach_tab,
            "note": "geometric screening only: spherical reach to a top-down pre-pose flange; no IK, joint limits or collisions"}


# ------------------------------------------------------- frame mapping for the cuRobo service ------------------------
def to_reference_frame(T_world: np.ndarray, side: str, variant: Dict, reference: Dict) -> np.ndarray:
    """The planner service is started once with the reference bases. To plan for a variant base, express a world pose
    so that its pose relative to the *reference* base equals its pose relative to the *variant* base:
    T' = T_ref_base · T_var_base^-1 · T."""
    return _base_T(reference, side) @ np.linalg.inv(_base_T(variant, side)) @ T_world


def map_point(p, side: str, variant: Dict, reference: Dict) -> List[float]:
    T = np.eye(4); T[:3, 3] = p
    return to_reference_frame(T, side, variant, reference)[:3, 3].tolist()


# ------------------------------------------------------------- seeds and frozen scenes --------------------------------
def heldout_seeds(cfg: Dict, name: str = "heldout_v1") -> List[int]:
    s = cfg["seeds"][name]
    return [int.from_bytes(hashlib.sha256(f"{s['namespace']}/{i}".encode()).digest()[:4], "big") for i in range(int(s["count"]))]


def freeze_scenes(cfg: Dict, tasks: List[Tuple[str, str]], geo: Optional[Dict] = None, datagen_cfg: Optional[Dict] = None,
                  setup: Optional[Dict] = None) -> Dict[str, Any]:
    """Sample world-frame scenes once (reference layout) with datagen's SceneSampler and the held-out seeds; the same
    scenes are reused for every spacing level. Scene content does not depend on the arm bases (SceneSampler places
    objects in the station frame); only the arm-A role does, and it is recorded."""
    from crossbot.datagen import config as dcfg
    from crossbot.datagen.randomize import SceneSampler, station_geometry
    datagen_cfg = datagen_cfg or dcfg.load()
    geo = geo or station_geometry()
    smp = SceneSampler(datagen_cfg, geo)
    out = {"station": station_fingerprint(), "seeds": cfg["seeds"]["heldout_v1"], "scenes": []}
    for task, variant in tasks:
        for i, seed in enumerate(heldout_seeds(cfg)):
            sc = _sample_with_seed(smp, task, variant, seed)
            out["scenes"].append({"task": task, "variant": variant, "index": i, "seed": seed, "scene": sc})
    setup = setup or load_setup()
    out["conflicts_by_level"] = {f"{lv:.2f}": sum(1 for s_ in out["scenes"] if scene_conflicts(s_["scene"], variant_setup(setup, lv), cfg))
                                 for lv in cfg["independent_variable"]["levels"]}
    return out


def scene_conflicts(scene: Dict, setup: Dict, cfg: Dict) -> List[str]:
    """Objects/fixtures of a frozen scene that overlap a base keep-out disc at this layout (such a trial is
    infeasible by construction: report it, never move the object)."""
    r0 = cfg["screening"]["base_keepout_radius_m"]; out = []
    items = [(o.get("id", o.get("family", "object")), o["pos"], 0.05) for o in scene.get("objects", [])]
    items += [(k, f["pos"], f.get("radius", 0.2 if k == "tray" else 0.1)) for k, f in scene.get("fixtures", {}).items()]
    for side in ("left", "right"):
        b = np.array(setup["arms"][side]["base_xy"], float)
        for name, p, r in items:
            if np.linalg.norm(np.array(p[:2], float) - b) < r0 + r:
                out.append(f"{name} overlaps the {side} base")
    return out


def _sample_with_seed(smp, task, variant, seed):
    class _J:                                          # SceneSampler only needs .seed, .task, .variant, .split, .to_dict()
        def __init__(s): s.seed, s.task, s.variant, s.split = seed, task, variant, "test"
        def to_dict(s): return {"task": s.task, "variant": s.variant, "seed": s.seed, "split": s.split, "heldout": "base_spacing/heldout/v1"}
    return smp.sample(_J())


# --------------------------------------------------------------------- statistics -------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant pairs b (A ok, B fail) and c (A fail, B ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)
