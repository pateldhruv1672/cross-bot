"""Round 6 offline (no Isaac): re-solve the D00864 spout approach/target with the finger links checked.

From serve_v1's recorded start (cup on the table, arms at home) and its scene, for each approach mix x wrist yaw spread x
in-slot target (away from the machine body, lateral away from the steam wand): plan the side grasp + lift (cuRobo
plan_grasp), the upright-checked carry (collect.carry_plan logic), the slide in (held cup attached, fingers enabled), the
lower onto the drip tray (support = tray/plinth) and the post-release slide out (fingers enabled, gripper gate). Reports the
service gates and independent clearances: gripper spheres and the real gripper COLLISION MESHES (URDF, drive at the
planning lock and at the recorded hold angle) to the UNPADDED steam wand / boxes, and the true cup surface to unpadded boxes.

    PYTHONPATH=.:tools/envs python tools/datagen/offline_spout_solve.py --episode /tmp/serve_v1 --out /tmp/spout_solve.json
"""
import argparse, ast, json, math, sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools/envs"), str(ROOT / "tools/datagen")]
from crossbot.datagen import world as W, randomize, config, held_spheres as HS, fill as FILL
from crossbot.datagen.objects import asset_config
import crossbot.datagen.curobo_service as CS
import coffee_station as cs
from urdf_fk import URDF

GRIPPER_MESH_LINKS = ("left_finger", "right_finger", "left_inner_knuckle", "right_inner_knuckle", "left_outer_knuckle", "right_outer_knuckle", "xarm_gripper_base_link")


def collector_ns():
    tree = ast.parse((ROOT / "tools/datagen/collect.py").read_text()); ns = {"np": np, "math": math}
    want_fn = {"support_under", "cartesian_chains", "place_contact"}
    want_c = {"SPOUT_SLIDE_M", "SPOUT_RELEASE_M", "SPOUT_GRASP_FRAC", "SIDE_TCP_MIN_M", "SPOUT_PROFILE", "CONTACT_BAND_M", "CONTACT_FOOTPRINT_M", "CONTACT_PEN_TOL_M"}
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want_fn) or
            (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want_c for t in n.targets))]
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns); return ns


def T_of(p, q):
    return CS.T_from(p, q)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--probe", action="store_true", help="only the chosen case + adversarial contact probes")
    a = ap.parse_args()
    C = collector_ns(); ep = Path(a.episode)
    meta = json.loads((ep / "meta.json").read_text()); rows = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
    sc = meta["scene"]; S = randomize.SceneSampler(config.load()); geo = S.geo; geo["stand"] = cs.stand_pose(randomize.load_setup())
    side = sc["goal"].get("arm") or "left"; other = "right" if side == "left" else "left"; o = sc["objects"][0]
    spout = sc["goal"]["spout"]; cfg = asset_config("D00864")
    svc = CS.PlannerService(); slots = svc.attach_slots(); layout = HS.layout_for_slots(slots); Scup = HS.cup_spheres(cfg, layout); surf = HS.surface_samples(cfg)
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"]]
    boxes = {b["name"]: b for b in obs}; wand = boxes["machine_steam_wand"]
    row0 = rows[0]; q0 = row0["arms"][side]["q"]; osph = svc.spheres(other, row0["arms"][other]["q"])
    fy = math.radians(geo["machine"]["facing"]); md = np.array([math.cos(fy), math.sin(fy), 0.0]); lat = np.array([-md[1], md[0], 0.0])
    # wand side: sign of the wand centre along lat relative to the outlet -> lateral shifts go the other way
    wand_side = float(np.sign(np.dot(np.asarray(wand["pos"][:2]) - np.asarray(spout["xy"]), lat[:2])))
    hold_norm = [rw["arms"][side]["gripper"] for rw in rows if rw["phase"] == "carry"]
    urdf = URDF(str(Path(svc.mp.kinematics.config.kinematics_config.urdf_path) if hasattr(svc.mp.kinematics.config.kinematics_config, "urdf_path") else
                    "/home/digital-twin-admin/Dhruv/xarm_bimanual/configs/curobo/xarm7_gripper.urdf"),
                "/home/digital-twin-admin/Dhruv/third_party/xarm_ros2")
    verts = {l: urdf.collision_vertices(l)[::3] for l in GRIPPER_MESH_LINKS}
    jn = [f"joint{i}" for i in range(1, 8)]
    def mesh_points(q7, drive):
        Pz = urdf.link_poses({**dict(zip(jn, q7)), "drive_joint": drive}); Tb = svc.base[side]; out = []
        for l, V in verts.items():
            if len(V):
                T = Tb @ Pz[l]; out.append(V @ T[:3, :3].T + T[:3, 3])
        return np.concatenate(out)
    # URDF FK check against the planner's FK
    Pz = urdf.link_poses(dict(zip(jn, q0))); f = svc.fk(side, q0)
    fk_err = float(np.linalg.norm((svc.base[side] @ Pz["link_tcp"])[:3, 3] - np.asarray(f["pos"]))) if "link_tcp" in Pz else None

    def min_box(points, b, pad=0.0):
        T = T_of(b["pos"], b.get("quat", [1, 0, 0, 0])); Ti = np.linalg.inv(T); h = np.asarray(b["dims"]) / 2 + pad
        P = points @ Ti[:3, :3].T + Ti[:3, 3]; d = np.abs(P) - h
        return float((np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0.0)).min())

    def path_mesh_clearance(qs, drives, names=("machine_steam_wand",), every=3):
        res = {}
        for drive in drives:
            best = {n: 9.0 for n in names}
            for qq in list(qs[::every]) + [qs[-1]]:
                P = mesh_points(qq[:7], drive)
                for n in names:
                    best[n] = min(best[n], min_box(P, boxes[n]))
            res[f"drive_{drive:.3f}"] = {n: round(v * 1000, 2) for n, v in best.items()}
        return res

    def cup_clearance(qs, T_tool_cup):
        best = (9.0, None)
        for qq in list(qs[::3]) + [qs[-1]]:
            f = svc.fk(side, qq); Tc = T_of(f["pos"], f["quat"]) @ T_tool_cup; P = surf[::5] @ Tc[:3, :3].T + Tc[:3, 3]
            for b in obs:
                d = min_box(P, b)
                if d < best[0]:
                    best = (d, b["name"])
        return {"min_mm": round(best[0] * 1000, 2), "obstacle": best[1]}

    def model_at(T_tool, T_tool_cup):
        Tc = T_tool @ T_tool_cup; p = Tc[:3, 3]; q = CS.R_to_quat(Tc[:3, :3])
        box = W.object_box(o, name="carried"); box["pos"] = [float(p[0]), float(p[1]), float(p[2]) + box["dims"][2] / 2]
        return {"box": box, "spheres": HS.spheres_world(Scup, p, q)}, p

    mixes = W.SPOUT_MIXES[:1] if a.probe else (W.SPOUT_MIXES[:2] if a.quick else W.SPOUT_MIXES)
    spreads = (0,) if a.probe else (0, -10, 10)
    targets = [(C["SPOUT_PROFILE"]["away_m"], C["SPOUT_PROFILE"]["lateral_away_from_wand_m"])] if a.probe else \
        [(aw, la) for aw in (0.014, 0.017, 0.020) for la in (0.0, 0.004, 0.008) if math.hypot(aw, la) <= 0.022 + 1e-9]
    drives = [0.05] + ([round(float(np.median(hold_norm)) * 0.85, 4)] if hold_norm else [])
    results = []
    for mix, sp in itertools.product(mixes, spreads):
        d = W.spout_approach_dir(geo["machine"], geo["arm_bases"][side], spout["xy"], mix); theta = math.atan2(d[1], d[0])
        h = o["dims"]["h"]; g = W.side_grasp_candidates(o, theta, spread_deg=(sp,), z_frac=max(C["SPOUT_GRASP_FRAC"], C["SIDE_TCP_MIN_M"] / h))[0]
        rg = svc.plan_grasp(side=side, q_start=q0, grasps=[g], obstacles=obs + [W.object_box(o, name="grasp_target")], other_spheres=osph, approach=0.07, lift=0.05, lift_axis="x", lift_sign=1.0)
        base = {"mix": list(mix), "spread_deg": sp}
        if not rg.get("success"):
            results.append(dict(base, stage="grasp", status=rg.get("status"))); continue
        qL = rg["lift"]["q"][-1]; fL = svc.fk(side, qL); TL = T_of(fL["pos"], fL["quat"])
        Tcup_lift = T_of([o["pos"][0], o["pos"][1], o["pos"][2] + 0.05], W.yaw_quat(o["yaw_deg"])); T_tool_cup = np.linalg.inv(TL) @ Tcup_lift
        dt = np.array([math.cos(g["yaw"]), math.sin(g["yaw"]), 0.0]); off = np.asarray(g["pos"]) - np.asarray(o["pos"])
        axis_tool = HS.up_axis_in_tool(g["quat"], W.yaw_quat(o["yaw_deg"]))
        for aw, la in targets:
            spot = np.array([spout["xy"][0], spout["xy"][1], spout["z_base"] + C["SPOUT_PROFILE"]["drop_m"]]) + aw * md - wand_side * la * lat
            ins = spot + off; pre = ins - C["SPOUT_SLIDE_M"] * dt
            rec = dict(base, away_mm=aw * 1000, lateral_away_from_wand_mm=la * 1000, cup_axis_to_outlet_mm=round(math.hypot(aw, la) * 1000, 1))
            up = {"axis_tool": axis_tool, "max_tilt_deg": FILL.spill_limits(cfg, 0.0)["plan_max_deg"]}
            att, _ = model_at(TL, T_tool_cup)
            rc = svc.plan_pose(side=side, q_start=qL, goal={"pos": pre.tolist(), "quat": g["quat"]}, obstacles=obs, other_spheres=osph, attach=att, upright=up)
            if not rc.get("success") and "upright_violation" in str(rc.get("status")):
                for wps in C["cartesian_chains"](np.asarray(fL["pos"]), {"pos": pre.tolist(), "quat": g["quat"]}):
                    rc2 = svc.plan_waypoints(side=side, q_start=qL, waypoints=wps, obstacles=obs, other_spheres=osph, attach=att, upright=up)
                    if rc2.get("success"):
                        rc = dict(rc2, upright_fallback=True); break
            rec["carry"] = {"success": bool(rc.get("success")), "status": rc.get("status"), "max_tilt_deg": rc.get("max_tilt_deg"), "gate": rc.get("gate"), "fallback": bool(rc.get("upright_fallback"))}
            if not rc.get("success"):
                results.append(rec); continue
            qC = rc["traj"]["q"][-1]; fC = svc.fk(side, qC); att, _ = model_at(T_of(fC["pos"], fC["quat"]), T_tool_cup)
            rs = svc.plan_waypoints(side=side, q_start=qC, waypoints=[{"pos": ins.tolist(), "quat": g["quat"]}], obstacles=obs, other_spheres=osph, attach=att)
            rec["slide"] = {"success": bool(rs.get("success")), "status": rs.get("status"), "gate": rs.get("gate")}
            if not rs.get("success"):
                tr = rs.get("rejected_traj")
                if tr:
                    rec["slide"]["rejected_mesh_mm"] = path_mesh_clearance(tr["q"], drives)
                results.append(rec); continue
            rec["slide"]["mesh_mm"] = path_mesh_clearance(rs["traj"]["q"], drives); rec["slide"]["cup_unpadded"] = cup_clearance(rs["traj"]["q"], T_tool_cup)
            qS = rs["traj"]["q"][-1]; fS = svc.fk(side, qS); att, cup_p = model_at(T_of(fS["pos"], fS["quat"]), T_tool_cup)
            low = ins - np.array([0, 0, C["SPOUT_PROFILE"]["drop_m"] - C["SPOUT_RELEASE_M"]])
            sup, con = C["place_contact"](obs, spot[:2], spout["z_base"], cup_p)
            rl = svc.plan_waypoints(side=side, q_start=qS, waypoints=[{"pos": low.tolist(), "quat": g["quat"]}], obstacles=obs, other_spheres=osph, attach=dict(att, support=sup, contact=con))
            if a.probe:   # adversarial probes on this case (must refuse) + the nominal lower above (must pass)
                deep = low - np.array([0, 0, C["SPOUT_RELEASE_M"] + 0.010])                       # cup base 10 mm into the tray
                rd = svc.plan_waypoints(side=side, q_start=qS, waypoints=[{"pos": deep.tolist(), "quat": g["quat"]}], obstacles=obs, other_spheres=osph, attach=dict(att, support=sup, contact=con))
                wcon = dict(con, ref_min_z=con["ref_min_z"]); rw = svc.plan_waypoints(side=side, q_start=qC, waypoints=[{"pos": ins.tolist(), "quat": g["quat"]}], obstacles=obs, other_spheres=osph,
                                                                                 attach=dict(model_at(T_of(fC["pos"], fC["quat"]), T_tool_cup)[0], support=["machine_steam_wand"], contact=wcon))
                rec["probes"] = {"lower_10mm_into_tray": {"success": bool(rd.get("success")), "status": rd.get("status"), "contact": (rd.get("gate") or {}).get("contact")},
                                 "slide_wand_as_support": {"success": bool(rw.get("success")), "status": rw.get("status")},
                                 "lower_nominal": {"success": bool(rl.get("success")), "status": rl.get("status"), "contact": (rl.get("gate") or {}).get("contact")}}
                print("PROBE", json.dumps(rec["probes"], default=str), flush=True)
            rec["lower"] = {"success": bool(rl.get("success")), "status": rl.get("status"), "gate": rl.get("gate"), "support": sup}
            if not rl.get("success"):
                results.append(rec); continue
            rec["lower"]["mesh_mm"] = path_mesh_clearance(rl["traj"]["q"], drives); rec["lower"]["cup_unpadded"] = cup_clearance(rl["traj"]["q"], T_tool_cup)
            qD = rl["traj"]["q"][-1]; fD = svc.fk(side, qD)
            ro = svc.plan_waypoints(side=side, q_start=qD, waypoints=[{"pos": (np.asarray(fD["pos"]) - C["SPOUT_SLIDE_M"] * dt).tolist(), "quat": g["quat"]}],
                                    obstacles=obs, other_spheres=osph, disable_contact=False, check_gripper=True)
            rec["slide_out"] = {"success": bool(ro.get("success")), "status": ro.get("status"), "gate": ro.get("gate")}
            if ro.get("success"):
                rec["slide_out"]["mesh_mm"] = path_mesh_clearance(ro["traj"]["q"], [0.0, 0.05])        # opened gripper
            results.append(rec)
            print("RES", json.dumps({k: rec[k] for k in ("mix", "spread_deg", "away_mm", "lateral_away_from_wand_mm")}),
                  {k: rec[k]["success"] for k in ("carry", "slide", "lower", "slide_out") if k in rec}, flush=True)
    out = {"episode": str(ep), "slots": slots, "layout_spheres": int(len(Scup)), "urdf_fk_vs_planner_tcp_m": fk_err, "drives_rad": drives,
           "wand": wand, "results": results, "model_metrics": {k: (round(v * 1000, 2) if isinstance(v, float) else v) for k, v in HS.cover_metrics(cfg, Scup).items()}}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print("SOLVE_DONE", len(results), flush=True)


if __name__ == "__main__":
    main()
