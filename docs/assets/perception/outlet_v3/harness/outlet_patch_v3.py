
def run_outlet_capture(ep):
    """Outlet v2 capture (pre-registered prereg.json): crossbot/perception/capture_protocol.run_viewpoints drives each
    viewpoint: home -> start-state check -> plan (roll variants only) -> execute -> reach check -> record.
    The outlet point is a PRIVILEGED evaluation label only; it is not used for any capture decision."""
    import capture_protocol as CP
    from crossbot.datagen.curobo_service import T_from, R_to_quat
    pre = json.load(open(os.environ["CROSSBOT_PV_PLAN"]))
    side, other, camera = "left", "right", "left_wrist"
    tcp, q = _tcp(ep, side)
    mount = np.linalg.inv(T_from(tcp, q)) @ T_of(f"{rigs[camera].path}/color", True)
    point = np.asarray(geo["machine"]["features"]["spout"], float)
    tol = CP.ReachTolerance(**pre["capture_protocol"]["tolerance"])

    def _quiet(fn):
        writer, ep.w = ep.w, None
        try:
            return fn()
        finally:
            ep.w = writer

    def go_home():
        """Joint-space move to the FIXED HOME joint vector (no pose goal -> same IK branch by construction)."""
        q0 = ep.q(side); err0 = float(np.max(np.abs(q0 - HOME)))
        if err0 < 0.02:
            return {"ok": True, "status": "already_home", "q_err_rad": round(err0, 4)}
        qs = CP.joint_path(q0, HOME, 0.02)
        rep = CP.path_report(qs, lambda q: pl.spheres(side=side, q=list(map(float, q))), obstacles(ep.sc),
                             pl.spheres(side=other, q=ep.q(other).tolist()), tol)
        if not rep["clear"]:
            return {"ok": False, "status": "joint_home_path_collides", "path": rep, "q_err_rad": round(err0, 4)}
        ep.phase = "validation_home_not_recorded"
        _quiet(lambda: (ep.follow(side, {"dt": 0.05, "q": qs.tolist()}, C.GRIPPER_OPEN), ep.step(48)))
        err = float(np.max(np.abs(ep.q(side) - HOME)))
        ok = CP.same_branch(ep.q(side), HOME, 0.05)
        return {"ok": ok, "status": "joint_home" if ok else "joint_home_tracking_failed", "q_err_rad": round(err, 4), "n_waypoints": len(qs)}

    def reset_home():
        """EVALUATION-ONLY capture harness action (unrecorded sim joint reset). Not deployment recovery evidence."""
        c = ep.ctl[side]; full = c.q().copy(); full[c.arm_idx] = HOME
        c.a.set_dof_positions(full.reshape(1, -1)); c.a.set_dof_position_targets(full.reshape(1, -1))
        ep.tgt[side] = (HOME.copy(), C.GRIPPER_OPEN); ep.phase = "validation_harness_reset_not_recorded"
        _quiet(lambda: ep.step(60))
        err = float(np.max(np.abs(ep.q(side) - HOME)))
        return {"ok": err < 0.05, "q_err_rad": round(err, 4), "sim_step": int(ep.k)}

    def start_state():
        return (pl.spheres(side=side, q=ep.q(side).tolist()), obstacles(ep.sc), pl.spheres(side=other, q=ep.q(other).tolist()))

    def plan(vp):
        wanted = np.asarray(vp["T_world_optical"], float); r = {"success": False, "status": "not_tried"}
        for roll in (0., np.pi, np.pi / 2, -np.pi / 2):
            rr = np.eye(4); rr[:2, :2] = [[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]]
            Tw = wanted @ rr; goal = Tw @ np.linalg.inv(mount)
            r = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": goal[:3, 3].tolist(), "quat": R_to_quat(goal[:3, :3]).tolist()},
                             obstacles=obstacles(ep.sc), other_spheres=pl.spheres(side=other, q=ep.q(other).tolist()))
            if r.get("success"):
                return {"success": True, "status": r.get("status"), "roll": roll, "traj": r["traj"], "T_want": Tw,
                        "q_goal": np.asarray(r["traj"]["q"][-1], float)}
        return {"success": False, "status": str(r.get("status") or r.get("error"))[:200]}

    def execute(p):
        ep.phase = "validation_reposition_not_recorded"
        _quiet(lambda: (ep.follow(side, p["traj"], C.GRIPPER_OPEN), ep.step(48)))

    def measured():
        return T_of(f"{rigs[camera].path}/color", True), ep.q(side)

    def record(vp, rec):
        camT = T_of(f"{rigs[camera].path}/color", True)
        pc = np.linalg.inv(camT) @ np.r_[point, 1.]
        K = RIG_K["color"]; u = K["fx"] * pc[0] / pc[2] + K["cx"]; v = K["fy"] * pc[1] / pc[2] + K["cy"]
        ep.perception_label = {"concept": "spout", "viewpoint_id": vp["id"], "set": vp["set"], "arm": side, "camera": camera,
                               "requested_distance_m": vp["range_m"], "requested_elev_deg": vp["elev_deg"],
                               "requested_azimuth_deg": vp["azimuth_deg_from_machine_front"], "reach": rec.get("reach", {}).copy(),
                               "point_world_privileged_eval_only": point.tolist(),
                               "pixel_privileged_eval_only": [float(u), float(v)], "capture_protocol": CP.SCHEMA}
        ep.perception_label["reach"].pop("T_meas", None)
        ep.phase = "validation_spout_" + vp["id"]
        for _ in range(3): RenderingManager.render(); [rg.fetch() for rg in rigs.values()]
        ep.step(6 * SUB)
        ep.perception_label = None

    ops = CP.ViewpointOps(go_home, reset_home, start_state, plan, execute, measured, record)
    recs = CP.run_viewpoints(pre["viewpoints"], ops, tol, log=lambda r: print("VIEWPOINT", json.dumps(r, default=str)[:700], flush=True))
    return {"ok": False, "failure": "evaluation-only, not a manipulation success", "evaluation_only": True,
            "capture_plan": pre["capture_plan_id"], "viewpoints": recs, "summary": CP.summarize(recs)}

