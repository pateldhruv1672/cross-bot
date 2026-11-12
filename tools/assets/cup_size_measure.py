"""Offline measurements for the D00864 size variants (no Isaac physics; pxr only to read the derived lid mesh).

For 1.00x (reference) and every scale in crossbot.datagen.objects.ASSET_SCALES:
  geometry   rim/base diameters, height, interior, usable/brim volume, headspace, lid flange/bead radial clearance, seat
  mass       shell + liquid per fill (mass, COM, principal inertia), lid
  spheres    held-cup 30-sphere profile model (LAYOUT_32 scaled, generated from the SCALED profile) coverage, and the held-lid
             32-sphere model (LID_LAYOUT scaled) coverage against the derived lid mesh vertices, same metrics as 1.00x
  gripper    side grasp used at the spout (collect._side_pick z_frac rule), top-down cup grasp, lid grasp choice/margins
  spout      cup at the reviewed in-slot target (collect.spout_targets, profile model) vs the planner's machine boxes
             (unpadded; nominal layout L0), outlet offset from the cup axis vs inner rim, outlet height above the rim
    ~/Dhruv/IsaacSim/.../python.sh tools/assets/cup_size_measure.py --out docs/assets/cup_sizes/measurements.json
"""
import argparse, ast, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs")]
from crossbot.datagen import objects as O, held_spheres as HS, lid as LIDM, fill as FILL, world as W, multitable as MT

FINGER_HALF_WIDTH_M = 0.017     # finger extent about the TCP across the closing axis (collect.SIDE_TCP_MIN_M comment)
SIDE_TCP_MIN_M = 0.066          # collect: gripper housing clearance above the support (physical, unchanged)
SPOUT_GRASP_FRAC = 0.75         # collect: side-grasp TCP at 75 % of the cup height ...


def collect_fn(names):
    src = (ROOT / "tools/datagen/collect.py").read_text(); tree = ast.parse(src); ns = {"np": np, "math": math}
    body = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in names)]
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns); return ns


def obb_signed(p, box):
    from crossbot.datagen.held_spheres import quat_to_R
    R = quat_to_R(box.get("quat", [1, 0, 0, 0])); q = R.T @ (np.asarray(p, float) - np.asarray(box["pos"], float)); h = np.asarray(box["dims"], float) / 2
    d = np.abs(q) - h; out = np.linalg.norm(np.maximum(d, 0)); inside = min(float(d.max()), 0.0)
    return out if out > 0 else inside


def lid_points(cfg):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(str(Path(cfg["cache_dir"]) / cfg["derived"]["lid"])); m = UsdGeom.Mesh(st.GetPrimAtPath("/Lid/visual"))
    return np.array(m.GetPointsAttr().Get(), float)


def lid_cover(cfg, layout):
    base = cfg["lid"]["flange_bottom_z_m"]; top = cfg["lid"]["top_z_m"]; S = HS.lid_spheres(base, layout); P = lid_points(cfg)[::4]
    d = np.linalg.norm(P[:, None, :] - S[None, :, :3], axis=2) - S[None, :, 3]; out = np.maximum(d.min(1), 0.0)
    skirt = P[:, 2] < base + 0.008 * cfg.get("scale", 1.0)
    return {"n": int(len(S)), "uncovered_max_m": float(out.max()), "uncovered_skirt_max_m": float(out[skirt].max()), "uncovered_dome_max_m": float(out[~skirt].max()),
            "over_below_base_m": float(max(0.0, base - float((S[:, 2] - S[:, 3]).min()))), "over_above_top_m": float((S[:, 2] + S[:, 3]).max() - top),
            "over_radial_m": float((np.hypot(S[:, 0], S[:, 1]) + S[:, 3]).max() - cfg["lid"]["outer_d"] / 2), "mesh_points_checked": int(len(P))}


def one(scale, ns, geo_l0):
    cfg = O.asset_config("D00864", scale); s = float(cfg.get("scale", 1.0)); c = cfg["cup"]; L = cfg["lid"]; I = cfg["interior"]
    rep = {"scale": s, "config": cfg.get("config_file"), "derived_usd_sha256": cfg["derived"].get("outputs_sha256")}
    rin_b = I["cone_k"] * I["brim_z_m"] + I["cone_b"] - I["wall_thickness_m"]
    clear = L.get("radial_clearance_flange_to_bead_m")
    if not clear:          # the hand-built 1.00x config does not carry it: read the 1.00x derived report
        rp = json.loads((Path(cfg["cache_dir"]) / cfg["derived"]["report"]).read_text())["parts"]["lid"]
        clear = rp["radial_clearance_flange_to_bead_m"]; L = dict(L, flange_lead_in_inner_r_m=rp["flange_lead_in_inner_r_m"])
    rep["geometry"] = {"rim_outer_d_mm": c["top_d"] * 1e3, "base_d_mm": c["bottom_d"] * 1e3, "height_mm": c["h"] * 1e3,
                       "inner_d_brim_mm": 2 * rin_b * 1e3, "floor_z_mm": I["floor_z_m"] * 1e3, "usable_full_ml": I["usable_full_volume_ml"],
                       "brim_full_ml": I.get("brim_full_volume_ml"), "full_level_z_mm": I["full_level_z_m"] * 1e3,
                       "headspace_full_mm": (I["brim_z_m"] - I["full_level_z_m"]) * 1e3, "sleeve_thickness_mm": c["sleeve_thickness_m"] * 1e3,
                       "sleeve_z_mm": [v * 1e3 for v in c["sleeve_z_m"]], "cone_half_angle_deg": math.degrees(math.atan(c["cone_k"])),
                       "lid_outer_d_mm": L["outer_d"] * 1e3, "lid_height_mm": (L["top_z_m"] - L["flange_bottom_z_m"]) * 1e3,
                       "lid_seat": {"flange_bottom_z_mm": L["flange_bottom_z_m"] * 1e3, "ceiling_z_mm": L["ceiling_z_m"] * 1e3, "top_z_mm": L["top_z_m"] * 1e3},
                       "lid_radial_clearance_flange_to_bead_mm": {"min": min(clear.values()) * 1e3 if clear else None, "max": max(clear.values()) * 1e3 if clear else None,
                                                                   "per_band": {k: round(v * 1e3, 3) for k, v in clear.items()}},
                       "lid_flange_inner_r_mm": {k: v * 1e3 for k, v in (L.get("flange_lead_in_inner_r_m") or {}).items()}}
    rep["mass"] = {f: {"mass_g": v["payload_mass_kg"] * 1e3, "volume_ml": v["volume_ml"], "com_mm": [x * 1e3 for x in v["payload_com_m"]],
                       "principal_inertia_kgm2": v["principal_inertia"], "level_z_mm": None if v["level_z_m"] is None else v["level_z_m"] * 1e3}
                   for f, v in cfg["fill_variants"].items()}
    rep["mass"]["lid"] = {"mass_g": L["mass_kg"] * 1e3}; rep["mass"]["cup_shell_g"] = cfg["cup_shell"]["mass_kg"] * 1e3
    rep["spill_proxy"] = {f: FILL.spill_limits(cfg, fr) for f, fr in (("half", 0.5), ("full", 1.0))}
    lay = HS.LAYOUT_32 if s == 1.0 else HS.scaled_layout(HS.LAYOUT_32, s); S = HS.cup_spheres(cfg, lay)
    rep["held_cup_spheres"] = {"layout": lay, **HS.cover_metrics(cfg, S), "spheres": np.round(S, 6).tolist()}
    llay = HS.LID_LAYOUT if s == 1.0 else HS.scaled_layout(HS.LID_LAYOUT, s, HS.LID_LAYOUT_LENGTH_KEYS)
    rep["held_lid_spheres"] = {"layout": llay, **lid_cover(cfg, llay), "spheres": np.round(HS.lid_spheres(L["flange_bottom_z_m"], llay), 6).tolist()}
    # gripper fit -------------------------------------------------------------------------------------------------------
    h = c["h"]; z_tcp = h * max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h); r_at = float(HS.outer_radius(cfg, z_tcp))
    band = [z_tcp - FINGER_HALF_WIDTH_M, min(z_tcp + FINGER_HALF_WIDTH_M, h)]
    rep["gripper"] = {"side_grasp_spout": {"tcp_z_mm": z_tcp * 1e3, "tcp_z_frac": z_tcp / h, "housing_rule_active": SIDE_TCP_MIN_M / h > SPOUT_GRASP_FRAC,
                                           "tcp_below_rim_mm": (h - z_tcp) * 1e3, "finger_contact_band_on_cup_mm": [b * 1e3 for b in band],
                                           "contact_band_height_mm": (band[1] - band[0]) * 1e3, "finger_extends_above_rim_mm": max(0.0, z_tcp + FINGER_HALF_WIDTH_M - h) * 1e3,
                                           "cup_width_at_tcp_mm": 2 * r_at * 1e3, "gripper_open_gap_mm": LIDM.GRIPPER_OPEN_GAP_M * 1e3,
                                           "clearance_per_side_open_mm": (LIDM.GRIPPER_OPEN_GAP_M - 2 * r_at) / 2 * 1e3,
                                           "on_sleeve": bool(c["sleeve_z_m"][0] <= z_tcp <= c["sleeve_z_m"][1])}}
    g = O.grasp_spec("cup_asset", {}, cfg if s != 1.0 else None)
    rep["gripper"]["top_down_cup"] = {"tcp_z_mm": g["z"] * 1e3, "width_mm": g["width"] * 1e3, "on_sleeve": bool(c["sleeve_z_m"][0] <= g["z"] <= c["sleeve_z_m"][1]),
                                      "fits_open_gripper": bool(g["width"] < O.GRIPPER_MAX_OPEN_M - 0.012)}
    lg = LIDM.choose_lid_grasp(cfg.get("lid_grip"))
    rep["gripper"]["lid"] = {"choice": lg["choice"], "options": {k: {kk: (round(vv * 1e3, 3) if isinstance(vv, float) and kk not in ("theta_deg", "taper_deg") else vv)
                                                                     for kk, vv in o.items()} for k, o in lg["options"].items()}}
    # spout ------------------------------------------------------------------------------------------------------------
    f = geo_l0["machine"]["features"]; sp = np.array(f["cup_place"][:2]); z0 = float(f["cup_place"][2]); fy = math.radians(geo_l0["machine"]["facing"])
    md = np.array([math.cos(fy), math.sin(fy)]); wand = next(b for b in W.static_obstacles(geo_l0) if b["name"] == "machine_steam_wand")
    spot = ns["spout_targets"](sp.tolist(), z0, np.zeros(3), np.array([1.0, 0, 0]), md, True, wand["pos"][:2])[0]
    ax = np.asarray(cfg["interior"]["axis_xy_m"]); P = HS.surface_samples(cfg) - np.r_[ax, 0] + np.array([spot[0], spot[1], z0])
    boxes = [b for b in W.static_obstacles(geo_l0) if b["name"].startswith("machine")]
    per = {b["name"]: min(obb_signed(p, b) for p in P[::7]) for b in boxes}
    sup = [b["name"] for b in boxes if abs(b["pos"][2] + b["dims"][2] / 2 - z0) <= 0.003]       # boxes whose top is the support level
    body = {k: v for k, v in per.items() if k != "machine_steam_wand" and k not in sup}
    rep_support = {"support_boxes": sup, "cup_vs_support_mm": {k: round(per[k] * 1e3, 2) for k in sup},
                   "support_note": "cup base rests ON these (top within 3 mm of the drip-grid height); excluded from clearance"}
    outlet_off = float(np.linalg.norm(np.asarray(f["spout"][:2]) - np.asarray(spot[:2])))
    rep["spout"] = {**rep_support, "per_box_clearance_mm": {k: round(v * 1e3, 2) for k, v in per.items()}, "target_xy": [float(spot[0]), float(spot[1])], "rule": "collect.spout_targets(profile=True): 14 mm out from the body, 4 mm away from the wand (unchanged task target)",
                    "min_clearance_to_machine_boxes_mm": min(body.values()) * 1e3, "nearest_box": min(body, key=body.get),
                    "clearance_to_wand_mm": per.get("machine_steam_wand", float("nan")) * 1e3,
                    "outlet_offset_from_cup_axis_mm": outlet_off * 1e3, "inner_rim_radius_mm": rin_b * 1e3,
                    "outlet_inside_rim_margin_mm": (rin_b - outlet_off) * 1e3,
                    "brew_xy_tol_mm": 22.0, "rim_margin_at_brew_tol_mm": (rin_b - 0.022) * 1e3,
                    "outlet_above_rim_mm": (float(f["spout"][2]) - (z0 + h)) * 1e3, "outlet_above_full_level_mm": (float(f["spout"][2]) - (z0 + I["full_level_z_m"])) * 1e3,
                    "note": "machine boxes = the planner's mesh-part boxes (unpadded) at the nominal layout L0; the cup rests ~4 mm higher on the D00154 drip-tray hull in Isaac"}
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    ns = collect_fn({"SPOUT_PROFILE", "SPOUT_DROP_M", "SPOUT_SLIDE_M", "spout_targets"})
    geo = MT.table_geometry(*MT.NOMINAL)
    out = {"tool": "tools/assets/cup_size_measure.py", "scales": {}}
    for s in (1.0,) + tuple(O.ASSET_SCALES):
        out["scales"][f"{s:.2f}"] = one(s, ns, geo)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    for k, r in out["scales"].items():
        g = r["geometry"]; c = r["held_cup_spheres"]; l = r["held_lid_spheres"]; sg = r["gripper"]["side_grasp_spout"]; sp = r["spout"]
        print(k, "h %.1f rim %.1f base %.1f full %.1f ml head %.1f clr %.2f-%.2f | cup unc %.2f top %.2f bot %.2f rad %.2f | lid unc %.2f sk %.2f below %.2f | side tcp %.1f band %.1f above %.1f | spout clr %.1f wand %.1f rimmargin %.1f outlet>rim %.1f | lid %s" % (
            g["height_mm"], g["rim_outer_d_mm"], g["base_d_mm"], g["usable_full_ml"], g["headspace_full_mm"], g["lid_radial_clearance_flange_to_bead_mm"]["min"], g["lid_radial_clearance_flange_to_bead_mm"]["max"],
            c["uncovered_max_m"] * 1e3, c["over_top_m"] * 1e3, c["over_bottom_m"] * 1e3, c["over_radial_m"] * 1e3, l["uncovered_max_m"] * 1e3, l["uncovered_skirt_max_m"] * 1e3, l["over_below_base_m"] * 1e3,
            sg["tcp_z_mm"], sg["contact_band_height_mm"], sg["finger_extends_above_rim_mm"], sp["min_clearance_to_machine_boxes_mm"], sp["clearance_to_wand_mm"], sp["outlet_inside_rim_margin_mm"], sp["outlet_above_rim_mm"], r["gripper"]["lid"]["choice"]))


if __name__ == "__main__":
    main()
