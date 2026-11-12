
def run_outlet_capture(ep):
    """Perception Phase A (plan supplemental_capture_plan.json, A_outlet): planned left-wrist viewpoints toward the spout
    outlet. Each viewpoint is attempted with roll variants about the optical axis only (same view direction); if cuRobo
    finds no collision-free plan it is LOGGED as infeasible and NOT replaced by another view. Every reached view is
    recorded as a 6-frame stationary burst with all 3 D435i, whatever it shows (occluded views are labelled negatives).
    The outlet point is a PRIVILEGED evaluation label only."""
    from crossbot.datagen.curobo_service import T_from, R_to_quat
    plan = json.load(open(os.environ["CROSSBOT_PV_PLAN"]))
    vps = plan["phases"]["A_outlet"]["viewpoints"]
    side, other, camera = "left", "right", "left_wrist"
    tcp, q = _tcp(ep, side)
    mount = np.linalg.inv(T_from(tcp, q)) @ T_of(f"{rigs[camera].path}/color", True)
    point = np.asarray(geo["machine"]["features"]["spout"], float)
    outcomes = []
    for vp in vps:
        wanted = np.asarray(vp["T_world_optical"], float)
        r, used = None, None
        for roll in (0., np.pi, np.pi / 2, -np.pi / 2):
            rr = np.eye(4); rr[:2, :2] = [[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]]
            goal = wanted @ rr @ np.linalg.inv(mount)
            r = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": goal[:3, 3].tolist(), "quat": R_to_quat(goal[:3, :3]).tolist()},
                             obstacles=obstacles(ep.sc), other_spheres=pl.spheres(side=other, q=ep.q(other).tolist()))
            if r.get("success"):
                used = roll; break
        record = {"concept": "spout", "viewpoint_id": vp["id"], "arm": side, "camera": camera,
                  "requested_distance_m": vp["range_m"], "requested_elev_deg": vp["elev_deg"],
                  "requested_azimuth_deg": vp["azimuth_deg_from_machine_front"], "planned": bool(r.get("success")),
                  "roll_used_rad": used, "point_world_privileged_eval_only": point.tolist(),
                  "plan_status": {k: (str(v)[:200]) for k, v in r.items() if k not in ("traj",)} if not r.get("success") else "success"}
        if not r.get("success"):
            record["outcome"] = "infeasible_logged_not_substituted"
            outcomes.append(record); print("VIEWPOINT", json.dumps(record, default=str)[:600], flush=True); continue
        writer, ep.w = ep.w, None
        ep.phase = "validation_reposition_not_recorded"; ep.follow(side, r["traj"], C.GRIPPER_OPEN); ep.step(48)
        ep.w = writer
        camT = T_of(f"{rigs[camera].path}/color", True)
        pc = np.linalg.inv(camT) @ np.r_[point, 1.]
        K = RIG_K["color"]; u = K["fx"] * pc[0] / pc[2] + K["cx"]; v = K["fy"] * pc[1] / pc[2] + K["cy"]
        zt = wanted[:3, 2]; za = camT[:3, 2]
        record.update({"actual_distance_m": float(np.linalg.norm(pc[:3])), "pixel_privileged_eval_only": [float(u), float(v)],
                       "in_frustum_proxy_only": bool(pc[2] > 0 and 0 <= u < 848 and 0 <= v < 480),
                       "reached_pos_err_mm": float(1000 * np.linalg.norm(camT[:3, 3] - wanted[:3, 3])),
                       "reached_axis_err_deg": float(np.degrees(np.arccos(np.clip(zt @ za, -1, 1)))),
                       "visibility_precheck": "frustum proxy only here; depth-consistency visibility is computed from the recorded depth (eval)",
                       "outcome": "recorded"})
        ep.perception_label = record; ep.phase = "validation_spout_" + vp["id"]
        for _ in range(3): RenderingManager.render(); [rg.fetch() for rg in rigs.values()]
        ep.step(6 * SUB); outcomes.append(record); print("VIEWPOINT", json.dumps(record, default=str)[:600], flush=True)
    ep.perception_label = None
    return {"ok": False, "failure": "evaluation-only, not a manipulation success", "evaluation_only": True,
            "capture_plan": "A_outlet", "viewpoints": outcomes, "reached": sum(bool(o.get("planned")) for o in outcomes)}

