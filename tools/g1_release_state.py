
import json, sys, numpy as np
sys.path.insert(0, ".")
from crossbot.robots.g1 import release_plan as RP
from crossbot.robots.g1.model import default_model, WAIST_JOINTS, ARM_JOINTS
from crossbot.robots.g1.ik import ArmIK, quat_xyzw_to_matrix
from crossbot.robots.g1.tray import FLAT_TRAY
m = default_model(); iks = {s: ArmIK(s) for s in ("left", "right")}
run = sys.argv[1]; robot = sys.argv[2]; idxs = [int(x) for x in sys.argv[3].split(",")]
ep = __import__("glob").glob(run + "/episodes/*")[0]
meta = json.load(open(ep + "/meta.json")); rows = [json.loads(l) for l in open(ep + "/steps.jsonl")]
tr = json.load(open(run + "/trace.json"))[robot]
summ = json.load(open(run + "/summary.json")); res = [r for r in summ["results"] if r["trace_key"] == robot][0]
bn = meta["body_joint_names"]; hn = meta["hand_joint_names"]
def world_torso(s):
    q = dict(zip(bn, s["body_q"])); Tp = np.eye(4); Tp[:3, :3] = quat_xyzw_to_matrix(s["imu_sim"]["quat_xyzw"]); Tp[:3, 3] = s["pelvis"]
    return Tp @ m.transform("pelvis", "torso_link", q), q
def tray_world(s, Twt, q):
    t = s["t_sensor"]["sim_s"]; rr = min(tr, key=lambda r: abs(r["t"] - t))
    z = np.array(rr["tray_up"]); z /= np.linalg.norm(z)
    Wl = Twt @ iks["left"].fk(np.array(s["arms"]["left"]["q"])); Wr = Twt @ iks["right"].fk(np.array(s["arms"]["right"]["q"]))
    pl, pr = np.array(rr["wrist_in_tray"]["left"]), np.array(rr["wrist_in_tray"]["right"])
    yw = Wl[:3, 3] - Wr[:3, 3]; yt = pl - pr
    # yaw: rotate tray frame about z so that the tray-frame wrist baseline maps onto the world baseline
    yw_h = yw - z * (yw @ z); ang_w = np.arctan2(yw_h[1], yw_h[0]); ang_t = np.arctan2(yt[1], yt[0])
    yaw = ang_w - ang_t
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0]); x -= z * (x @ z); x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = s["tray"]
    # check: wrists predicted in tray frame vs trace
    Ti = np.linalg.inv(T)
    err = [float(np.linalg.norm((Ti @ Wl)[:3, 3] - pl)), float(np.linalg.norm((Ti @ Wr)[:3, 3] - pr))]
    return T, err, rr["t"]
out = {}
for i in idxs:
    s = rows[i]; Twt, q = world_torso(s); Tw_tray, err, tt = tray_world(s, Twt, q)
    Ttt = np.linalg.inv(Twt) @ Tw_tray
    hq = dict(zip(hn, s["hand_q"]))
    ctx = RP.ReleaseContext(T_torso_tray=Ttt, q_arm={sd: s["arms"][sd]["q"] for sd in ("left", "right")}, hand_q=hq,
                            pelvis_height=float(s["pelvis"][2]), tray=FLAT_TRAY,
                            tray_vs_dest_xy=tuple(np.array(res["place"]["tray_vs_dest_mm"][:2]) / 1000.0))
    Ti = np.linalg.inv(Ttt)
    obs = RP.tray_boxes(FLAT_TRAY) + RP.stand_boxes(ctx.tray_vs_dest_xy)
    per = {}
    for sd in ("left", "right"):
        P = RP.collision_points(sd, ctx.q_arm[sd], hq, Ti)
        c, o = RP.min_clearance(P, obs)
        per[sd] = {"min_clear_mm": round(1000 * c, 1), "to": o, "lowest_under_floor_mm": round(1000 * float(P[(np.abs(P[:, 1]) < 0.224) & (np.abs(P[:, 0]) < 0.1645)][:, 2].max()) if np.any((np.abs(P[:, 1]) < 0.224) & (np.abs(P[:, 0]) < 0.1645)) else None, 1)}
    out[i] = {"phase": s["phase"], "t": s["t_sensor"]["sim_s"], "trace_t": tt, "wrist_reconstruction_err_mm": [round(1000 * e, 1) for e in err],
              "T_torso_tray_xyz_mm": [round(1000 * v, 1) for v in Ttt[:3, 3]], "pelvis_z": round(float(s["pelvis"][2]), 4), "per_side": per}
print(json.dumps(out, indent=1))
