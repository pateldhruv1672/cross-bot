"""G1 start sequence pieces validated on the Spark in cafe_start_r6 (commit 3d62f36), as reusable code for hosts other than
station_pickup.py (the café host binds the G1 through crossbot.robots.g1.cafe_body:CafeG1BodyR6).

- wrap_policy_attitude_ahrs(e, odom): the lower-body policy reads attitude from attitude_filter.MahonyAHRS v2 (pelvis IMU only),
  yaw from the leg odometry (station_pickup --policy-attitude ahrs).
- set_bench_arms(ctrl): GR00T default upper-body hold (arms 0 rad, Revo2 hands open) as the rate-limited goal (--walk-arms bench).
- StillYawBias: strict stillness detector, yaw gyro bias only (--still-bias). Port of the station_pickup.py block; same gates and
  numbers. Robot sensors only: joint encoders (stance, foot positions), pelvis IMU, the commanded velocity.
"""
import math

import numpy as np


def wrap_policy_attitude_ahrs(e, odom) -> dict:
    from crossbot.robots.g1.attitude_filter import MahonyAHRS
    odom.policy_ahrs = MahonyAHRS(bias0=getattr(odom, "gyro_bias", np.zeros(3)).copy())
    orig = e["state_est"]

    def _ahrs_state(_orig=orig, _od=odom):
        tr_e, w_e = _orig()
        if _od.policy_ahrs.q is None:
            return tr_e, w_e
        return np.concatenate([np.asarray(tr_e, float)[:3], _od.policy_ahrs.xyzw_with_yaw(_od.yaw)]), _od.policy_ahrs.gyro_c.copy()
    e["state_est"] = _ahrs_state
    a = odom.policy_ahrs
    return {"source": "attitude_filter.MahonyAHRS v2 (pelvis IMU only)", "kp": a.kp, "ki": a.ki, "acc_tol": a.acc_tol,
            "kp_start": a.kp_start, "w_gate": a.w_gate, "bias0": [round(float(v), 4) for v in a.bias], "yaw": "leg odometry"}


def set_bench_arms(ctrl) -> None:
    for s_ in ("left", "right"):
        ctrl.upper_goal[ctrl.arm_slices[s_]] = 0.0
        ctrl.hands.command(s_, np.zeros(6))


class StillYawBias:
    """1 s window: both feet in stance throughout, >= 2 s since the last foot lift (a foot leaving stance) and the last nonzero
    command, mean |a| within 0.2 m/s^2 of g; per axis |mean(gyro) - bias - kin| < 0.05 rad/s and std < 0.03 rad/s, kin = pelvis
    rate relative to the planted feet from the encoders (rotation of the foot-to-foot line: yaw and roll). Only the YAW bias is
    updated (first passing window sets it, later ones blend 0.3); roll/pitch stay with the stored calibration and the odometry's
    zero-velocity update. Call update() once per control tick (station_pickup: once per app update)."""

    def __init__(self, update_bias: bool = True):
        self.update_bias = update_bias
        self.W = []
        self.last_lift_t = None
        self.last_cmd_t = None
        self.still_last = -1e9
        self.still_t0 = None
        self.bias_set = False
        self.records = []

    def update(self, t: float, od, cmd) -> dict:
        """Returns a record when a window passed (rec["first"] marks the first), else None."""
        if getattr(od, "accel", None) is None or getattr(od, "_feet", None) is None or "left" not in od._feet or "right" not in od._feet:
            return None
        cmd = cmd or (0.0, 0.0, 0.0)
        if len(od.stance) < 2:
            self.last_lift_t = t
        if float(np.linalg.norm(cmd)) > 1e-6:
            self.last_cmd_t = t
        fv = np.asarray(od._feet["left"], float) - np.asarray(od._feet["right"], float)
        self.W.append((t, float(np.linalg.norm(od.accel)), math.atan2(fv[1], fv[0]), math.atan2(fv[2], math.hypot(fv[0], fv[1])), len(od.stance) == 2)
                      + tuple(float(v) for v in od.gyro))
        self.W = [s for s in self.W if s[0] >= t - 1.0]
        quiet = min(t - (self.last_lift_t if self.last_lift_t is not None else -1e9), t - (self.last_cmd_t if self.last_cmd_t is not None else -1e9), t)
        if not (len(self.W) >= 25 and self.W[-1][0] - self.W[0][0] >= 0.9 and quiet >= 2.0 and t - self.still_last >= 1.0):
            return None
        A = np.array(self.W); dt = A[-1, 0] - A[0, 0]
        if not (np.all(A[:, 4] > 0.5) and abs(float(A[:, 1].mean()) - 9.81) < 0.2):
            return None
        kin = np.zeros(3)
        kin[2] = -(np.unwrap(A[:, 2])[-1] - np.unwrap(A[:, 2])[0]) / dt
        kin[0] = -(A[-1, 3] - A[0, 3]) / dt
        G = A[:, 5:8]; b_old = np.asarray(od.gyro_bias, float).copy()
        mb = G.mean(axis=0) - kin
        elig = (np.abs(G.mean(axis=0) - b_old - kin) < 0.05) & (G.std(axis=0) < 0.03)
        elig[:2] = False
        if not elig.any():
            return None
        self.still_last = t; first = self.still_t0 is None
        if first:
            self.still_t0 = t
        rec = {"t": round(t, 3), "first": first, "quiet_s": round(float(quiet), 2)}
        if self.update_bias:
            b_new = b_old.copy()
            b_new[elig] = mb[elig] if not self.bias_set else 0.7 * b_old[elig] + 0.3 * mb[elig]
            self.bias_set = True
            od.gyro_bias[:] = b_new
            if getattr(od, "policy_ahrs", None) is not None:
                od.policy_ahrs.bias = np.asarray(b_new, float).copy()
            rec.update({"axes": [int(v) for v in elig], "window_mean_minus_kin": [round(float(v), 5) for v in mb],
                        "kin": [round(float(v), 5) for v in kin], "bias": [round(float(v), 5) for v in b_new]})
        self.records.append(rec)
        return rec


def move_g1_start(stage, pose) -> dict:
    """Setup action before play: put the café G1 (holder tagged crossbot:id g1) at a start/safe area pose [x, y, yaw_deg] by
    re-posing its holder about the robot's current position (robot start pose, not furniture). Returns old/new pose."""
    import math as _m
    from pxr import Gf, UsdGeom
    rob = [p for p in stage.Traverse() if p.GetCustomDataByKey("crossbot:id") == "g1"]
    if len(rob) != 1:
        raise RuntimeError(f"move_g1_start: expected one prim tagged crossbot:id g1, found {len(rob)}")
    hold = rob[0]; xc = UsdGeom.XformCache()
    rp = stage.GetPrimAtPath(str(hold.GetPath()) + "/robot")
    Mh = xc.GetLocalToWorldTransform(hold); Mr = xc.GetLocalToWorldTransform(rp)
    pr = Mr.ExtractTranslation(); y0 = _m.degrees(_m.atan2(Mr[0][1], Mr[0][0]))
    T1 = Gf.Matrix4d().SetTranslate(Gf.Vec3d(-pr[0], -pr[1], 0.0))
    Rz = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(pose[2]) - y0))
    T2 = Gf.Matrix4d().SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
    par = xc.GetParentToWorldTransform(hold)
    xf = UsdGeom.Xformable(hold); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(Mh * T1 * Rz * T2 * par.GetInverse())
    return {"old": [round(pr[0], 3), round(pr[1], 3), round(y0, 2)], "new": [float(v) for v in pose], "holder": str(hold.GetPath())}
