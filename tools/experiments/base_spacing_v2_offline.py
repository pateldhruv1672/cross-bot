"""Base-spacing ablation v2 OFFLINE checks (CPU only, no simulator, no planner service, no GPU).

Pre-registered in configs/experiments/base_spacing_v2.yaml (stage 1 and stage 1b). For every machine layout of the
multitable package (left L0-L7, right R0-R7 = matched blocks) and every total base gap (0.90 baseline, 0.95, 1.00, 1.05):
  stage 1  support (mounting plate on the table top), static collision (base keep-out vs machine footprint, tray, handover
           spot, bird-eye stand pole; plates vs each other), the existing spherical reach screen (base_spacing.screen),
           and the inter-arm minimum distance with both arms at HOME (link-origin polylines)
  stage 1b joint-limit IK (xArm-7 URDF, no collisions) for the poses the experts actually use: arm A press pre-pose and
           6 mm stroke for all 6 buttons (W.press_poses, both wrist rotations), the cup-slot side grasp pre-slot and insert
           for the 4 approach mixes (as tools/datagen/multitable_precheck.py), handover spot pre-poses; arm B handover and
           tray pre-poses (stage-2 definitions of tools/experiments/base_spacing.py)
Writes one JSON with every number; nothing here substitutes for the cuRobo stage-2 check.
    python tools/experiments/base_spacing_v2_offline.py --out docs/assets/base_spacing_v2/offline_checks.json
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs")]
from crossbot.experiments import base_spacing as B, xarm7_kin as K
from crossbot.datagen import multitable as M, world as W, randomize

TOOL_DOWN = [0.0, 1.0, 0.0, 0.0]
PRESS_OVERSHOOT_M = 0.006
BUTTONS = ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee")
HOME_PRECHECK = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]


def geo_for(layout, setup_path):
    old = os.environ.get("CROSSBOT_SETUP"); os.environ["CROSSBOT_SETUP"] = str(setup_path)
    try:
        g = M.table_geometry(*layout["pose"])
    finally:
        if old is None:
            os.environ.pop("CROSSBOT_SETUP", None)
        else:
            os.environ["CROSSBOT_SETUP"] = old
    return g


def ik_any(chain, bT, options, seeds):
    """options: list of [(pos, quat), (pos, quat)...] sequences (pre then stroke). Feasible if every pose of one option
    solves; the stroke is seeded from the pre-pose solution. Returns the best option record."""
    best = None
    for opt in options:
        rows, sd = [], seeds
        for pos, quat in opt:
            r = K.ik(chain, bT, pos, quat, sd); rows.append(r)
            if not r["ok"]:
                break
            sd = [r["q"]]
        ok = len(rows) == len(opt) and all(r["ok"] for r in rows)
        rec = {"ok": ok, "min_joint_margin_deg": round(min(r["joint_margin_deg"] for r in rows), 1) if ok else None,
               "worst_pos_err_mm": round(max(r["pos_err_mm"] for r in rows), 2), "poses": len(opt)}
        if best is None or (ok and (not best["ok"] or rec["min_joint_margin_deg"] > best["min_joint_margin_deg"])):
            best = rec
        if ok:
            break                      # first feasible option is enough for feasibility (margin reported for that option)
    return best


def targets_ik(geo, setup, side_a, side_b, chain, seeds, cup_h=0.1002):
    f = geo["machine"]["features"]; out = {side_a: {}, side_b: {}}
    bA, bB = K.base_T(setup, side_a), K.base_T(setup, side_b)
    for b in BUTTONS:
        quats, pre, push = W.press_poses(f, geo["machine"]["facing"], b, depth=PRESS_OVERSHOOT_M)
        quats = list(quats) + [W.qmul(q_, [0.0, 0.0, 0.0, 1.0]) for q_ in quats]
        out[side_a][f"press_{b}"] = ik_any(chain, bA, [[(pre, q_), (push, q_)] for q_ in quats], seeds)
    spout = np.array(f["cup_place"][:2]); z0 = float(f["cup_place"][2]); z = z0 + max(0.75 * cup_h, 0.066); opts = []
    for mix in W.SPOUT_MIXES:
        d = W.spout_approach_dir(geo["machine"], geo["arm_bases"][side_a], spout, mix); th = math.atan2(d[1], d[0])
        q_ = W.side_quat(th); ins = np.array([spout[0], spout[1], z]); opts.append([(ins - 0.13 * d, q_), (ins, q_)])
    out[side_a]["cup_slot"] = ik_any(chain, bA, opts, seeds)
    top = geo["top"]; hs = geo.get("handover_spot") or [0.0, 0.10]; tr = geo["tray_nominal"]
    for side, bT in ((side_a, bA), (side_b, bB)):
        for zz in (0.10, 0.03):
            out[side][f"handover_pre_{int(zz * 100)}cm"] = ik_any(chain, bT, [[([hs[0], hs[1], top + 0.06 + zz], TOOL_DOWN)]], seeds)
    for zz in (0.10, 0.03):
        out[side_b][f"tray_pre_{int(zz * 100)}cm"] = ik_any(chain, bB, [[([tr[0], tr[1], top + 0.02 + 0.06 + zz], TOOL_DOWN)]], seeds)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--layouts", default="")
    ap.add_argument("--no-ik", action="store_true")
    ap.add_argument("--materialize", default="", help="write setup_gap_<g>.json variants into this dir and exit")
    a = ap.parse_args()
    cfg = B.load_config(B.CONFIG_V2); setup = B.load_setup(ROOT); chain = K.Chain()
    if a.materialize:
        d = Path(a.materialize); d.mkdir(parents=True, exist_ok=True); man = {}
        for lv in cfg["independent_variable"]["levels"]:
            v = B.variant_from_gap(setup, lv, cfg); p = d / f"setup_gap_{int(round(lv * 100)):03d}.json"
            p.write_text(json.dumps(v, indent=1) + "\n"); man[p.name] = {"total_gap_m": lv, "sha256": B.file_sha256(p),
                                                                       "left": v["arms"]["left"]["base_xy"], "right": v["arms"]["right"]["base_xy"]}
        man["_source"] = {"baseline_setup_sha256": B.file_sha256(ROOT / "setup.json"), "config_sha256": B.file_sha256(B.CONFIG_V2),
                          "tool": "tools/experiments/base_spacing_v2_offline.py --materialize"}
        (d / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n"); print(json.dumps(man, indent=1)); return
    lays = [l for f in cfg["matched_blocks"]["layout_files"] for l in json.loads((ROOT / f).read_text())["layouts"]]
    if a.layouts:
        lays = [l for l in lays if l["id"] in a.layouts.split(",")]
    home = [math.radians(v) for v in setup["home_joints_deg"]]
    seeds = [home, HOME_PRECHECK] + K.seeds(home, cfg["stage_1b_ik"]["random_seeds"], 0, chain)[1:]
    res = {"stage": "offline_1_1b", "config": "configs/experiments/base_spacing_v2.yaml", "config_sha256": B.file_sha256(B.CONFIG_V2),
           "station": B.station_fingerprint(ROOT), "baseline_setup_sha256": B.file_sha256(ROOT / "setup.json"), "levels": {},
           "label": "OFFLINE geometry + joint-limit IK only: no collision-aware planning, no physics, no simulator; computed under the OLD fixed-baseline mount model (plate axis-aligned and centred on the base origin, base on the table top, no 8 mm plate); G1b mount support pending", "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tmp = Path(tempfile.mkdtemp(prefix="spacing_v2_"))
    for lv in cfg["independent_variable"]["levels"]:
        v = B.variant_from_gap(setup, lv, cfg); sp = tmp / f"setup_gap_{int(round(lv * 100)):03d}.json"
        sp.write_text(json.dumps(v, indent=1) + "\n")                 # byte-identical to the --materialize files (same sha256)
        sup = B.support_check(v, cfg); rows = []
        for lay in lays:
            t0 = time.time(); geo = geo_for(lay, sp)
            g_sc = B.screen(v, geo, B.v1_screen_cfg(cfg))
            col = B.static_collision_check(v, geo, cfg)
            side_a, side_b = g_sc["arm_a"], g_sc["arm_b"]
            row = {"layout": lay["id"], "side": lay.get("side", "left"), "machine_pose": lay["pose"], "arm_a": side_a,
                   "screen_pass": g_sc["screen_pass"], "screen_required_marginal": g_sc["required_marginal"], "screen_required_out": g_sc["required_out_of_reach"],
                   "reach_dist_m": {s: {n: x["dist_m"] for n, x in g_sc["reach"][s].items() if x["required"]} for s in g_sc["reach"]},
                   "collision": col, "inter_arm_home_min_m": round(B.inter_arm_home_distance(v, chain), 4)}
            if not a.no_ik:
                row["ik"] = targets_ik(geo, v, side_a, side_b, chain, seeds)
                row["ik_all_required_ok"] = all(x["ok"] for s in row["ik"].values() for x in s.values())
                row["ik_min_margin_deg"] = min((x["min_joint_margin_deg"] for s in row["ik"].values() for x in s.values() if x["ok"]), default=None)
            row["s"] = round(time.time() - t0, 1); rows.append(row)
            print(f"{lv:.2f} {lay['id']} A={side_a} screen={'ok' if g_sc['screen_pass'] else 'FAIL'} coll={'ok' if col['ok'] else col['problems']} "
                  f"ik={row.get('ik_all_required_ok')} margin={row.get('ik_min_margin_deg')} home_gap={row['inter_arm_home_min_m']} ({row['s']} s)", flush=True)
        res["levels"][f"{lv:.2f}"] = {"bases": {s: v["arms"][s]["base_xy"] for s in ("left", "right")}, "separation_m": round(B.separation(v), 4),
                                      "setup_variant_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(), "support": sup, "layouts": rows,
                                      "stage1_screen_pass_G1a_G2_G3": sup["side_edge_screen_ok"] and all(r["screen_pass"] and r["collision"]["ok"] for r in rows),
                                      "G1b_mount_support": sup["mount_support_status"],
                                      "stage1_pass": sup["ok"] and all(r["screen_pass"] and r["collision"]["ok"] for r in rows),   # False while G1b pending
                                      "stage1b_pass": None if a.no_ik else all(r["ik_all_required_ok"] for r in rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    for k, L in res["levels"].items():
        print(k, "G1a+G2+G3", L["stage1_screen_pass_G1a_G2_G3"], "G1b", L["G1b_mount_support"], "stage1 complete", L["stage1_pass"], "G4", L["stage1b_pass"])


if __name__ == "__main__":
    main()
