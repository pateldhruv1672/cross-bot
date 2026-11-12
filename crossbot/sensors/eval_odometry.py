"""Evaluate KISS-ICP lidar odometry (crossbot.sensors.lidar_odometry) against simulator ground truth.

Input: a directory written by isaac_motion_check.py (<robot>_scan_*.npz with sensor-frame xyz, t_offset_ns,
stamp_ns, and <robot>_poses.npz with the true world<-sensor poses). The odometry frame is the base frame at the first
scan, so ground truth is expressed the same way: T_gt(t) = T_wb(t0)^-1 T_wb(t).

Reports per robot: ATE (RMSE of position), final translation / yaw drift, drift as % of distance travelled, and
which stamp convention (scan start / mid / end) fits best.

    ~/Dhruv/envs/ros_py312/bin/python crossbot/sensors/eval_odometry.py runs/sensors/motion [--pose-time-shift 0]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crossbot.sensors.deskew import PoseHistory  # noqa: E402
from crossbot.sensors.lidar_odometry import LidarOdometry  # noqa: E402
from crossbot.sensors.specs import load_suite  # noqa: E402

SENSOR = {"g1": "mid360", "go2": "l1"}


def yaw(R):
    return np.degrees(np.arctan2(R[1, 0], R[0, 0]))


def evaluate(d: Path, robot: str, shift: float, voxel: float, deskew: bool):
    P = np.load(d / f"{robot}_poses.npz")
    h = PoseHistory(len(P["t"]) + 1)
    for t, T in zip(P["t"] + shift, P["T"]):
        h.add(float(t), T)
    T_bs = load_suite(robot).sensors[SENSOR[robot]].T_parent_sensor
    T_sb = np.linalg.inv(T_bs)
    odo = LidarOdometry(T_bs, voxel_size=voxel, deskew=deskew)
    files = sorted(glob.glob(str(d / f"{robot}_scan_*.npz")))
    est, gt = {"start": [], "mid": [], "end": []}, {"start": [], "mid": [], "end": []}
    T_wb0 = None
    for f in files:
        s = np.load(f)
        ts = float(s["stamp_ns"]) * 1e-9
        to = s["t_offset_ns"] * 1e-9
        mid, T_ob, _ = odo.update(s["xyz"], to, ts)
        stamps = {"start": ts + float(to.min()), "mid": mid, "end": ts + float(to.max())}
        if T_wb0 is None:  # odom frame = base at the stamp of the first estimate (mid-scan)
            T_wb0 = h.at([mid])[0] @ T_sb
        for k, tk in stamps.items():
            est[k].append(T_ob)
            gt[k].append(np.linalg.inv(T_wb0) @ h.at([tk])[0] @ T_sb)
    out = {"scans": len(files)}
    for k in ("start", "mid", "end"):
        E, G = np.stack(est[k]), np.stack(gt[k])
        dp = E[:, :3, 3] - G[:, :3, 3]
        out[f"ate_rmse_m@{k}"] = round(float(np.sqrt(np.mean(np.sum(dp ** 2, axis=1)))), 4)
    E, G = np.stack(est["mid"]), np.stack(gt["mid"])
    dist = float(np.sum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1)))
    fin = float(np.linalg.norm(E[-1, :3, 3] - G[-1, :3, 3]))
    dyaw = [(yaw(e[:3, :3]) - yaw(g[:3, :3]) + 180) % 360 - 180 for e, g in zip(E, G)]
    out.update({"distance_m": round(dist, 2), "final_error_m": round(fin, 4), "final_drift_pct": round(100 * fin / max(dist, 1e-9), 3),
                "yaw_err_deg_final": round(float(dyaw[-1]), 3), "yaw_err_deg_max": round(float(np.max(np.abs(dyaw))), 3),
                "z_err_m_max": round(float(np.max(np.abs(E[:, 2, 3] - G[:, 2, 3]))), 4)})
    return out


def evaluate_log(d: Path, robot: str, log: Path, shift: float):
    """Compare a lidar_odometry_node --log (stamp x y z qw qx qy qz, odom = base at the first estimate) with the truth."""
    P = np.load(d / f"{robot}_poses.npz")
    h = PoseHistory(len(P["t"]) + 1)
    for t, T in zip(P["t"] + shift, P["T"]):
        h.add(float(t), T)
    T_sb = np.linalg.inv(load_suite(robot).sensors[SENSOR[robot]].T_parent_sensor)
    rows = np.loadtxt(log, ndmin=2)
    rows = rows[(rows[:, 0] >= h.span[0]) & (rows[:, 0] <= h.span[1])]
    from crossbot.sensors.deskew import _quat_to_mat
    T_wb0 = h.at([rows[0, 0]])[0] @ T_sb
    E = np.tile(np.eye(4), (len(rows), 1, 1)); E[:, :3, 3] = rows[:, 1:4]; E[:, :3, :3] = _quat_to_mat(rows[:, 4:8])
    G = np.stack([np.linalg.inv(T_wb0) @ h.at([s])[0] @ T_sb for s in rows[:, 0]])
    G = np.linalg.inv(G[0]) @ G  # the node's odom origin is its own first estimate
    E = np.linalg.inv(E[0]) @ E
    dp = E[:, :3, 3] - G[:, :3, 3]
    dist = float(np.sum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1)))
    fin = float(np.linalg.norm(dp[-1]))
    dyaw = [(yaw(e[:3, :3]) - yaw(g[:3, :3]) + 180) % 360 - 180 for e, g in zip(E, G)]
    return {"estimates": int(len(rows)), "ate_rmse_m": round(float(np.sqrt(np.mean(np.sum(dp ** 2, axis=1)))), 4),
            "distance_m": round(dist, 2), "final_error_m": round(fin, 4), "final_drift_pct": round(100 * fin / max(dist, 1e-9), 3),
            "yaw_err_deg_max": round(float(np.max(np.abs(dyaw))), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pose-time-shift", type=float, default=0.0,
                    help="seconds added to stored pose times (1/60 for dumps written before the stamping fix)")
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--robots", default="g1,go2")
    ap.add_argument("--log", default="", help="evaluate a lidar_odometry_node --log instead of running KISS-ICP here")
    a = ap.parse_args()
    if a.log:
        rep = {r: evaluate_log(Path(a.dir), r, Path(a.log), a.pose_time_shift) for r in a.robots.split(",")}
        print(json.dumps(rep, indent=1))
        (Path(a.dir) / f"odometry_node_eval_{Path(a.log).stem}.json").write_text(json.dumps(rep, indent=2))
        return
    rep = {r: evaluate(Path(a.dir), r, a.pose_time_shift, a.voxel, not a.no_deskew) for r in a.robots.split(",")}
    rep["config"] = {"voxel_size": a.voxel, "deskew": not a.no_deskew, "pose_time_shift": a.pose_time_shift, "estimator": "kiss-icp 1.3.0"}
    print(json.dumps(rep, indent=1))
    (Path(a.dir) / "odometry_eval.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
