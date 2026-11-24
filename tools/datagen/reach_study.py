"""Reach study for the espresso machine with cuRobo IK (the planner the experts use).

For each candidate machine placement (front facing +x = 90 deg anticlockwise, user option A), checks whether the
coffee arm reaches every target the coffee tasks need, with the table and a coarse machine model as obstacles:
  * pre-press 6 cm above each panel button and the press pose 5 mm into it (tool down, any of 8 yaws)
  * cup under the spout: TCP at cup grasp height, tool horizontal pointing into the machine (+-30 deg), and the
    pre-insert pose 12 cm in front of it (side grasp, so the gripper never passes under the brew head from above)
Writes runs/reach_study/<name>.json.   ~/Dhruv/envs/curobo/bin/python tools/datagen/reach_study.py [--grid]
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def side_quat(theta):
    """Tool +z horizontal at world yaw theta, finger closing axis horizontal (tool x points down)."""
    d = np.array([math.cos(theta), math.sin(theta), 0.0]); y = np.cross([0, 0, 1.0], d); y /= np.linalg.norm(y); x = np.cross(y, d)
    R = np.stack([x, y, d], axis=1)
    from crossbot.datagen.curobo_service import R_to_quat
    return R_to_quat(R).tolist()


def machine_obstacles(feat, pos, facing_deg, dims, spec, top):
    """Body behind the brew recess + head above it + drip tray; the recess under the spout stays free."""
    w, d, h = dims; f = np.array([math.cos(math.radians(facing_deg)), math.sin(math.radians(facing_deg))])
    c = np.array(pos); q = [math.cos(math.radians(facing_deg + 90) / 2), 0, 0, math.sin(math.radians(facing_deg + 90) / 2)]
    recess = 0.10                                       # depth of the brew recess behind the front face
    back_d = d - recess; back_c = c - f * (recess / 2)
    sp_z = spec["spout"]["z"]
    head_z0 = sp_z + 0.01
    return [
        {"name": "machine_back", "dims": [w, back_d, h], "pos": [*back_c.tolist(), top + h / 2], "quat": q},
        {"name": "machine_head", "dims": [w, recess, h - head_z0], "pos": [*(c + f * (d / 2 - recess / 2)).tolist(), top + head_z0 + (h - head_z0) / 2], "quat": q},
        {"name": "machine_tray", "dims": [0.21, recess + spec["drip_tray"]["protrude"], spec["drip_tray"]["height"]],
         "pos": [*(c + f * (d / 2 - recess / 2 + spec["drip_tray"]["protrude"] / 2)).tolist(), top + spec["drip_tray"]["height"] / 2], "quat": q},
    ]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--grid", action="store_true"); ap.add_argument("--name", default="layout")
    ap.add_argument("--candidates", default="", help="x,y;x,y;... machine centres (facing 0) to verify with full cuRobo motion plans")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "envs"))
    import coffee_station as cs, yaml
    from crossbot.datagen import randomize, world as W
    from crossbot.datagen.curobo_service import PlannerService
    geo = randomize.station_geometry(); top = geo["top"]; spec = cs.MAGNIFICA
    lay = yaml.safe_load(open(ROOT / "envs/coffee_lab/layout.yaml"))
    svc = PlannerService()
    table = [{"name": "table", "dims": [geo["table_size"][0], geo["table_size"][1], 0.04], "pos": [0, 0, top - 0.02]}]
    base_xy = {s: np.asarray(b) for s, b in geo["arm_bases"].items()}

    def reach(side, poses, obstacles):
        svc.mp.update_world(svc._scene(side, obstacles, None))
        ik = svc.mp.ik_solver.solve_pose(svc._goal(side, poses), current_state=svc._js([0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]))
        return bool(ik.success.any())

    def evaluate(pos, facing, side):
        feat = cs.magnifica_features((pos[0], pos[1], top), facing); obs = table + W.machine_obstacles({**geo, "machine": {**geo["machine"], "pos": list(pos[:2]), "facing": facing, "features": feat}})
        f = np.array([math.cos(math.radians(facing)), math.sin(math.radians(facing))])
        out = {"buttons": {}, "dist_m": {}}
        for b, p in feat["buttons"].items():
            pre = [{"pos": [p[0], p[1], p[2] + 0.06], "quat": W.down_quat(k * math.pi / 4)} for k in range(8)]
            press = [{"pos": [p[0], p[1], p[2] + 0.005], "quat": W.down_quat(k * math.pi / 4)} for k in range(8)]
            out["buttons"][b] = {"pre": reach(side, pre, obs), "press": reach(side, press, obs)}
            out["dist_m"][b] = round(float(math.dist(base_xy[side], p[:2])), 3)
        cp = feat["cup_place"]; th0 = math.atan2(-f[1], -f[0])
        ins = [{"pos": [cp[0], cp[1], cp[2] + 0.045], "quat": side_quat(th0 + math.radians(dd))} for dd in (-30, -15, 0, 15, 30)]
        pre = [{"pos": [cp[0] + 0.12 * f[0], cp[1] + 0.12 * f[1], cp[2] + 0.045], "quat": side_quat(th0 + math.radians(dd))} for dd in (-30, -15, 0, 15, 30)]
        out["spout_insert"] = reach(side, ins, obs); out["spout_pre"] = reach(side, pre, obs)
        out["dist_m"]["spout"] = round(float(math.dist(base_xy[side], cp[:2])), 3)
        out["all"] = out["spout_insert"] and out["spout_pre"] and all(v["pre"] and v["press"] for k, v in out["buttons"].items() if k != "ground_coffee")
        return out


    LIM = np.radians(np.array([(-360, 360), (-117.972, 120), (-360, 360), (-10.9996, 225), (-360, 360), (-97, 180), (-360, 360)], float))
    HOME = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]

    def margin(traj):
        q = np.array(traj["q"]); return float(np.min(np.minimum(q - LIM[:, 0], LIM[:, 1] - q)))

    def plan_targets(pos, facing, side="left"):
        """Full collision-checked motions the experts execute: home -> pre-press -> press -> retreat for every
        panel button; home -> pre-insert (side grasp) -> straight insert under the spout -> straight retreat."""
        feat = cs.magnifica_features((pos[0], pos[1], top), facing); obs = table + W.machine_obstacles({**geo, "machine": {**geo["machine"], "pos": list(pos[:2]), "facing": facing, "features": feat}})
        f = np.array([math.cos(math.radians(facing)), math.sin(math.radians(facing))]); out = {"buttons": {}, "dist_m": {}}
        b0 = base_xy[side]
        for b, p in feat["buttons"].items():
            out["dist_m"][b] = round(float(math.dist(b0, p[:2])), 3)
            best = None
            quats, pre_p, push_p = W.press_poses(feat, facing, b)
            for k, qd in enumerate(quats):
                r1 = svc.plan_pose(side, HOME, {"pos": pre_p.tolist(), "quat": qd}, obs)
                if not r1["success"]:
                    continue
                q1 = r1["traj"]["q"][-1]
                r2 = svc.plan_waypoints(side, q1, [{"pos": push_p.tolist(), "quat": qd}], obs)   # contact links may touch the cap
                if not r2["success"]:
                    continue
                r3 = svc.plan_waypoints(side, r2["traj"]["q"][-1], [{"pos": pre_p.tolist(), "quat": qd}], obs)
                m = min(margin(r1["traj"]), margin(r2["traj"]), margin(r3["traj"]) if r3["success"] else 9)
                cand = {"ok": bool(r3["success"]), "pose_k": k, "joint_margin_rad": round(m, 3),
                        "axis": "horizontal" if abs(W.button_frame(feat, b)[1][2]) < 0.5 else "vertical"}
                if best is None or (cand["ok"], cand["joint_margin_rad"]) > (best["ok"], best["joint_margin_rad"]):
                    best = cand
            out["buttons"][b] = best or {"ok": False}
        cp = feat["cup_place"]; th0 = math.atan2(-f[1], -f[0]); out["dist_m"]["spout"] = round(float(math.dist(b0, cp[:2])), 3)
        best = None
        for dd in (0, -15, 15, -30, 30):
            q_ = W.side_quat(th0 + math.radians(dd)); zz = cp[2] + 0.07
            pre = {"pos": [cp[0] + 0.13 * f[0], cp[1] + 0.13 * f[1], zz], "quat": q_}; ins = {"pos": [cp[0], cp[1], zz], "quat": q_}
            r1 = svc.plan_pose(side, HOME, pre, obs)
            if not r1["success"]:
                continue
            r2 = svc.plan_waypoints(side, r1["traj"]["q"][-1], [ins], obs)
            if not r2["success"]:
                continue
            r3 = svc.plan_waypoints(side, r2["traj"]["q"][-1], [pre], obs)
            m = min(margin(r1["traj"]), margin(r2["traj"]), margin(r3["traj"]) if r3["success"] else 9)
            cand = {"ok": bool(r3["success"]), "approach_offset_deg": dd, "joint_margin_rad": round(m, 3)}
            if best is None or (cand["ok"], cand["joint_margin_rad"]) > (best["ok"], best["joint_margin_rad"]):
                best = cand
        out["spout"] = best or {"ok": False}
        # arm B: cup at the handover spot (top-down grasp at mug height) and above each tray corner
        bside = "right" if side == "left" else "left"; hs = geo.get("handover_spot") or [0.0, 0.10]
        tray = next((i for i in lay["xarm_station"]["items"] if i.get("semantic") == "tray"), None)
        tgt = {"handover_spot": [hs[0], hs[1], top + 0.055]}
        if tray:
            tx, ty = tray["pos"]
            for k, (dx, dy) in enumerate(((-0.15, -0.10), (0.15, -0.10), (-0.15, 0.10), (0.15, 0.10), (0, 0))):
                tgt[f"tray_{k}"] = [tx + dx, ty + dy, top + 0.065]
        out["arm_b"] = {}
        for n, xyz in tgt.items():
            ok = None
            for k in range(8):
                rr = svc.plan_pose(bside, HOME, {"pos": xyz, "quat": W.down_quat(k * math.pi / 4)}, obs)
                if rr["success"]:
                    ok = {"ok": True, "dist_m": round(float(math.dist(base_xy[bside], xyz[:2])), 3), "joint_margin_rad": round(margin(rr["traj"]), 3)}; break
            out["arm_b"][n] = ok or {"ok": False, "dist_m": round(float(math.dist(base_xy[bside], xyz[:2])), 3)}
        # arm A also must reach the handover spot to put the full cup down
        rr = svc.plan_pose(side, HOME, {"pos": tgt["handover_spot"], "quat": W.down_quat(0.0)}, obs)
        out["arm_a_handover"] = bool(rr["success"])
        out["base_separation_m"] = round(float(np.linalg.norm(base_xy["left"] - base_xy["right"])), 3)
        out["all_ok"] = out["spout"]["ok"] and all(v["ok"] for k, v in out["buttons"].items()) and out["arm_a_handover"] and all(v["ok"] for v in out["arm_b"].values())
        out["max_dist_m"] = max(out["dist_m"].values()); out["min_joint_margin_rad"] = min([v.get("joint_margin_rad", -9) for v in out["buttons"].values()] + [out["spout"].get("joint_margin_rad", -9)])
        return out
    m = next(x for x in lay["stations"]["xarm"]["items"] if x["id"] == "coffee_machine") if "stations" in lay else None
    cur = geo["machine"]; res = {"bases": {s: b.tolist() for s, b in base_xy.items()}, "current": {"pos": cur["pos"], "facing": cur["facing"]}}
    t = time.time()
    if not a.candidates:
        res["current"]["left"] = evaluate(cur["pos"], cur["facing"], "left")
    print("CURRENT", json.dumps(res["current"])[:400], flush=True)
    if a.grid:
        L, Wd = geo["table_size"]; w, d, h = cur["dims"]
        xs = np.round(np.arange(-L / 2 + d / 2, -0.30, 0.04), 3); ys = np.round(np.arange(-Wd / 2 + w / 2, Wd / 2 - w / 2 + 1e-9, 0.04), 3)
        grid = []
        for x in xs:
            for y in ys:
                if math.dist((x, y), base_xy["left"]) < 0.30:      # machine body would sit on the arm base
                    continue
                e = evaluate([float(x), float(y)], 0.0, "left"); grid.append({"pos": [float(x), float(y)], "all": e["all"], "spout": e["spout_insert"] and e["spout_pre"],
                                                                              "buttons_ok": sum(v["pre"] and v["press"] for v in e["buttons"].values()), "d_spout": e["dist_m"]["spout"]})
        res["grid"] = grid
        print("GRID feasible", [g["pos"] for g in grid if g["all"]], flush=True)
    if a.candidates:
        res["candidates"] = []
        for c in a.candidates.split(";"):
            x, y = map(float, c.split(","))
            e = plan_targets([x, y], 0.0); e["pos"] = [x, y]; res["candidates"].append(e)
            print("CAND", json.dumps(e), flush=True)
    res["seconds"] = round(time.time() - t, 1)
    out = ROOT / "runs/reach_study"; out.mkdir(parents=True, exist_ok=True); (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
