"""Offline (no Isaac) replay of serve_v1's carry and slide-in with the in-process cuRobo planner.

Reconstructs the recorded states (scene from meta.json, joints/poses from steps.jsonl) and plans:
  A. slide-in under the spout from the recorded end-of-carry state, with the generic capped box fit vs the measured-
     profile spheres (crossbot.datagen.held_spheres); dumps the spheres actually attached (world frame) and measures
     clearances along the planned path: model spheres vs padded and unpadded obstacles, and the true cup surface vs
     unpadded obstacles.
  B. the carry from the recorded start-of-carry state: free-space plan_pose (tilt measured), then the upright-checked
     carry (collect.carry_plan logic: service path check + Cartesian fallback), max planned tilt reported.

    PYTHONPATH=.:tools/envs python tools/datagen/offline_serve_check.py --episode <dir> --out <json>
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools/envs")]
from crossbot.datagen import world as W, randomize, config, held_spheres as HS
from crossbot.datagen.objects import asset_config
from crossbot.datagen.curobo_service import PlannerService, PAD, T_from
import coffee_station as cs

SPOUT_DROP_M, SPOUT_SLIDE_M = 0.022, 0.13          # values serve_v1 was recorded with (tools/datagen/collect.py at 02b293c)


def _collector_fn(name):
    """A pure helper taken from tools/datagen/collect.py (AST) so the offline replay uses the collector's own logic."""
    import ast
    tree = ast.parse((ROOT / "tools/datagen/collect.py").read_text()); fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np}; exec(compile(ast.Module(body=[fn], type_ignores=[]), "collect.py", "exec"), ns); return ns[name]


cartesian_chains = _collector_fn("cartesian_chains")
def _spout_targets():
    import ast
    tree = ast.parse((ROOT / "tools/datagen/collect.py").read_text()); ns = {"np": np}
    body = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("SPOUT_PROFILE", "SPOUT_DROP_M", "SPOUT_SLIDE_M") for t in n.targets)]
    body += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "spout_targets"]
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns); return ns
SPT = _spout_targets()


def box_sdf(p, box, pad=0.0):
    T = T_from(box["pos"], box.get("quat", [1, 0, 0, 0])); q = np.linalg.inv(T) @ np.r_[p, 1.0]
    h = np.asarray(box["dims"], float) / 2 + pad; d = np.abs(q[:3]) - h
    return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d[0], d[1], d[2]), 0.0))


def rel(T0, T1):
    return T1 @ np.linalg.inv(T0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="default", choices=["default", "slot_pad3", "slots32"],
                    help="slot_pad3: machine boxes padded 3 mm (pad_scale 0.6) for the slide; slots32: temp robot config with 32 "
                         "attached-object slots + held_spheres.LAYOUT_32 (proposal only; the repo config keeps 16)")
    a = ap.parse_args()
    import crossbot.datagen.curobo_service as CS
    if a.variant == "slots32":
        y = CS.CFG.read_text(); assert "attached_object: 16" in y
        tmp = Path("/tmp/xarm7_gripper_planning_slots32.yml"); tmp.write_text(y.replace("attached_object: 16", "attached_object: 32")); CS.CFG = tmp
    ep = Path(a.episode); meta = json.loads((ep / "meta.json").read_text()); rows = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
    sc = meta["scene"]; S = randomize.SceneSampler(config.load()); geo = S.geo; geo["stand"] = cs.stand_pose(randomize.load_setup())
    side = sc["goal"].get("arm") or "left"; other = "right" if side == "left" else "left"; o = sc["objects"][0]
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"]]
    cfg = asset_config("D00864"); Scup = HS.cup_spheres(cfg, HS.LAYOUT_32 if a.variant == "slots32" else HS.LAYOUT); surf = HS.surface_samples(cfg)
    obs_slide = [dict(b, pad_scale=0.6) if (a.variant == "slot_pad3" and b["name"].startswith("machine_")) else b for b in obs]
    spout = sc["goal"]["spout"]; svc = CS.PlannerService(); out = {"episode": str(ep), "side": side, "variant": a.variant}

    def models(row):
        p, q = row["object_pose"]["pos"], row["object_pose"]["quat"]
        box = W.object_box(o, name="carried"); box["pos"] = [p[0], p[1], p[2] + box["dims"][2] / 2]
        return {"box_fit": {"box": box}, "profile_spheres": {"box": dict(box), "spheres": HS.spheres_world(Scup, p, q)}}

    def attached_world(qs):
        idx = svc.mp.attachment_manager.kinematics_params.get_sphere_index_from_link_name("attached_object").cpu().numpy()
        _, _, sph = svc._fk(qs); s = sph[idx]; s = s[s[:, 3] > 0]
        Tb = svc.base[side]; return np.c_[(Tb[:3, :3] @ s[:, :3].T).T + Tb[:3, 3], s[:, 3]]

    def clearances(traj_q, row, S0):
        """Along the plan: the attached model spheres from FK (what the planner checked) vs padded/unpadded boxes, and
        the cup surface carried rigidly with the TCP vs unpadded boxes."""
        T0 = T_from(row["arms"][side]["tcp_pos"], row["arms"][side]["tcp_quat"]); Tc0 = T_from(row["object_pose"]["pos"], row["object_pose"]["quat"])
        names = [b["name"] for b in obs]; best = {"model_vs_padded": (9, None), "model_vs_unpadded": (9, None), "cup_vs_unpadded": (9, None)}
        per = {n: 9.0 for n in names}
        for i in range(0, len(traj_q), 3):
            qq = traj_q[i]; f = svc.fk(side, qq); T1 = T_from(f["pos"], f["quat"]); Tc = rel(T0, T1) @ Tc0
            Rr = rel(T0, T1); sw = np.c_[(Rr[:3, :3] @ S0[:, :3].T).T + Rr[:3, 3], S0[:, 3]]; pw = (Tc[:3, :3] @ surf.T).T + Tc[:3, 3]
            for b in obs:
                dpad = min(box_sdf(s[:3], b, PAD) - s[3] for s in sw); dun = min(box_sdf(s[:3], b) - s[3] for s in sw)
                dc = min(box_sdf(p, b) for p in pw[::7]); per[b["name"]] = min(per[b["name"]], dc)
                for k, v in (("model_vs_padded", dpad), ("model_vs_unpadded", dun), ("cup_vs_unpadded", dc)):
                    if v < best[k][0]:
                        best[k] = (v, b["name"])
        return {k: {"min_mm": round(v * 1000, 2), "obstacle": n} for k, (v, n) in best.items()} | {"cup_vs_unpadded_per_obstacle_mm": {n: round(v * 1000, 1) for n, v in sorted(per.items(), key=lambda t: t[1])[:5]}}

    # ---- A: slide-in from the recorded end of carry
    rowA = rows[-1]; qA = rowA["arms"][side]["q"]; osph = svc.spheres(other, rowA["arms"][other]["q"])
    tcp = np.asarray(rowA["arms"][side]["tcp_pos"]); gq = rowA["arms"][side]["tcp_quat"]; Rt = HS.quat_to_R(gq)
    dt = Rt[:, 2].copy(); dt[2] = 0; dt /= np.linalg.norm(dt)
    off = tcp - np.asarray(rowA["object_pose"]["pos"]); fy = math.radians(geo["machine"]["facing"]); mdir = [math.cos(fy), math.sin(fy)]
    ins = np.array([spout["xy"][0], spout["xy"][1], spout["z_base"] + SPOUT_DROP_M]) + off            # target serve_v1 used
    out["A"] = {"state_step": rowA["i"], "phase": rowA["phase"], "cup_pos": rowA["object_pose"]["pos"], "ins_tcp": ins.tolist(),
                "tcp_to_ins_mm": (1000 * (ins - tcp)).round(1).tolist(), "models": {}}
    mA = models(rowA)
    body = next(b for b in obs if b["name"] == "machine_machine_body")
    out["A"]["target_geometry"] = {"spout_xy_to_body_face_mm": round(box_sdf([spout["xy"][0], spout["xy"][1], body["pos"][2]], body) * 1000, 1),
                                    "cup_rim_radius_mm": round(cfg["cup"]["top_d"] / 2 * 1000, 2)}
    grid = [("box_fit", False), ("profile_spheres", False), ("profile_spheres", True)]
    for name, prof in grid:
        att = mA[name]; svc._prep(side, obs, osph, att, qA); S0 = attached_world(qA)
        if True:
            _, tgt, _, drop = SPT["spout_targets"](spout["xy"], spout["z_base"], off, dt, mdir, prof); back = 0.0; runs = []
            for k in range(5):                       # cuRobo's waypoint planner is stochastic
                r = svc.plan_waypoints(side=side, q_start=qA, waypoints=[{"pos": tgt.tolist(), "quat": gq}], obstacles=obs_slide, other_spheres=osph, attach=att)
                rr = {"success": bool(r.get("success")), "status": r.get("status"), "held_clearance_mm": r.get("held_clearance_mm"), "held_clearance_obstacle": r.get("held_clearance_obstacle")}
                trj = (r.get("traj") or r.get("rejected_traj"))
                if trj:
                    rr["independent"] = clearances(trj["q"], rowA, S0)
                runs.append(rr)
            Sw = np.c_[S0[:, :3] + (tgt - tcp), S0[:, 3]]; Tc = T_from(np.asarray(rowA["object_pose"]["pos"]) + (tgt - tcp), rowA["object_pose"]["quat"])
            pw = (Tc[:3, :3] @ surf.T).T + Tc[:3, 3]
            at = {"model_vs_padded_mm": {b["name"]: round(min(box_sdf(s[:3], b, PAD) - s[3] for s in Sw) * 1000, 1) for b in obs if b["name"].startswith("machine_")},
                  "cup_vs_unpadded_mm": {b["name"]: round(min(box_sdf(p, b) for p in pw[::5]) * 1000, 1) for b in obs if b["name"].startswith("machine_")}}
            at = {k: dict(sorted(v.items(), key=lambda t: t[1])[:4]) for k, v in at.items()}
            cup_axis_to_outlet = float(np.linalg.norm((np.asarray(rowA["object_pose"]["pos"]) + (tgt - tcp))[:2] - np.asarray(spout["xy"])))
            out["A"]["models"][f"{name}@{'profile_target' if prof else 'serve_v1_target'}"] = {"runs": runs, "target_tcp": tgt.tolist(), "drop_mm": drop * 1000, "attach_info": r.get("attach_info"), "at_target": at,
                                                                         "cup_axis_to_outlet_mm": round(cup_axis_to_outlet * 1000, 1),
                                                                         "spheres_world_at_start": S0.round(5).tolist()}
    # ---- B: carry from the recorded start of the carry phase
    rowB = next(rw for rw in rows if rw["phase"] == "carry"); qB = rowB["arms"][side]["q"]; osph = svc.spheres(other, rowB["arms"][other]["q"])
    _, insP, pre, _ = SPT["spout_targets"](spout["xy"], spout["z_base"], off, dt, mdir, True)
    attB = models(rowB)["profile_spheres"]; up = {"axis_tool": HS.up_axis_in_tool(rowB["arms"][side]["tcp_quat"], rowB["object_pose"]["quat"]), "max_tilt_deg": HS.UPRIGHT_MAX_DEG}
    goal = {"pos": pre.tolist(), "quat": rowB["arms"][side]["tcp_quat"]}
    out["B"] = {"state_step": rowB["i"], "pre_tcp": pre.tolist(), "recorded_max_cup_tilt_deg": round(max(math.degrees(math.acos(max(-1, min(1, HS.quat_to_R(rw["object_pose"]["quat"])[2, 2])))) for rw in rows if rw["phase"] == "carry"), 1)}
    free = []
    for k in range(3):                              # free-space plans, tilt only measured (no refusal)
        r = svc.plan_pose(side=side, q_start=qB, goal=goal, obstacles=obs, other_spheres=osph, attach=attB, upright=dict(up, max_tilt_deg=999))
        free.append({"success": bool(r.get("success")), "status": r.get("status"), "max_tilt_deg": r.get("max_tilt_deg"), "held_clearance_mm": r.get("held_clearance_mm")})
    out["B"]["free_space_plans"] = free
    r = svc.plan_pose(side=side, q_start=qB, goal=goal, obstacles=obs, other_spheres=osph, attach=attB, upright=up)
    rec = {"free_space": {"success": bool(r.get("success")), "status": r.get("status"), "max_tilt_deg": r.get("max_tilt_deg"), "held_clearance_mm": r.get("held_clearance_mm")}}
    if not r.get("success") and "upright_violation" in str(r.get("status")):
        import importlib.util, types
        rec["cartesian_fallback"] = []
        p0 = np.asarray(svc.fk(side, qB)["pos"])
        for wps in cartesian_chains(p0, goal):
            r2 = svc.plan_waypoints(side=side, q_start=qB, waypoints=wps, obstacles=obs, other_spheres=osph, attach=attB, upright=up)
            rec["cartesian_fallback"].append({"n_waypoints": len(wps), "success": bool(r2.get("success")), "status": r2.get("status"), "max_tilt_deg": r2.get("max_tilt_deg"), "held_clearance_mm": r2.get("held_clearance_mm")})
            if r2.get("success"):
                break
        r = r2
    out["B"]["upright_carry"] = rec
    if r.get("success"):                            # and the slide-in from where this carry ends
        qe = r["traj"]["q"][-1]; fe = svc.fk(side, qe)
        attE = {"box": attB["box"], "spheres": HS.spheres_world(Scup, (np.asarray(rowB["object_pose"]["pos"]) + np.asarray(fe["pos"]) - np.asarray(rowB["arms"][side]["tcp_pos"])).tolist(), rowB["object_pose"]["quat"])}
        for k in range(3):
            r3 = svc.plan_waypoints(side=side, q_start=qe, waypoints=[{"pos": insP.tolist(), "quat": goal["quat"]}], obstacles=obs_slide, other_spheres=osph, attach=attE)
            out["B"].setdefault("slide_in_after_upright_carry@profile_target", []).append({"success": bool(r3.get("success")), "status": r3.get("status"), "held_clearance_mm": r3.get("held_clearance_mm"), "held_clearance_obstacle": r3.get("held_clearance_obstacle")})
    out["model_metrics"] = {k: (round(v * 1000, 2) if isinstance(v, float) else v) for k, v in HS.cover_metrics(cfg, Scup).items()}
    out["profile_spheres_cup_frame"] = Scup.round(5).tolist()
    out["obstacles"] = [b for b in obs if b["name"].startswith("machine_")]
    Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print("OFFLINE_DONE", flush=True)


if __name__ == "__main__":
    main()
