#!/usr/bin/env python3
"""Equivalence of crossbot.pilot.laser_projection.CloudToScan (laptop port) with the REAL pointcloud_to_laserscan node.

Spark, isolated ROS domain, no simulator: start the repo's Nav2 launch with only the static TFs + pointcloud_to_laserscan
(slam_mode:=none nav:=false, wall clock), publish recorded L1 clouds (pilot recordings, sensor frame) on a private topic,
receive the real node's /scan and compare every ray with the port on the same points.

    ROS_DOMAIN_ID=71 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST /usr/bin/python3 tools/pilot/scan_port_equivalence.py \
        --clouds ~/Dhruv/data/go2nav_eq --out docs/assets/pilot/scan_port_equivalence/result.json
"""
import argparse, glob, json, os, signal, subprocess, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topic", default="/eq/cloud")
    a = ap.parse_args()
    from crossbot.pilot.laser_projection import CloudToScan
    port = CloudToScan.for_robot("go2")
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    lp = subprocess.Popen(["ros2", "launch", os.path.join(REPO, "launch", "nav_go2.launch.py"), "use_sim_time:=false", "slam_mode:=none",
                           "nav:=false", f"cloud_topic:={a.topic}", "lidar_frame:=utlidar_lidar"], env=env, cwd=REPO,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import LaserScan, PointCloud2, PointField
        rclpy.init()
        n = rclpy.create_node("scan_port_equivalence")
        got = {}
        n.create_subscription(LaserScan, "/scan", lambda m: got.__setitem__((m.header.stamp.sec, m.header.stamp.nanosec), m), qos_profile_sensor_data)
        pub = n.create_publisher(PointCloud2, a.topic, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        t0 = time.time()
        while pub.get_subscription_count() == 0 and time.time() - t0 < 30:
            rclpy.spin_once(n, timeout_sec=0.1)
        time.sleep(3.0)                                         # static TFs latched
        files = sorted(glob.glob(os.path.join(a.clouds, "*.npz")))
        res, frames = [], 0
        for k, f in enumerate(files):
            xyz = np.load(f)["xyz"].astype(np.float32)
            m = PointCloud2(); m.header.frame_id = "utlidar_lidar"
            m.header.stamp.sec, m.header.stamp.nanosec = 1000 + k, 0
            m.height, m.width = 1, len(xyz); m.is_bigendian = False; m.point_step = 12; m.row_step = 12 * len(xyz); m.is_dense = True
            m.fields = [PointField(name=c, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, c in enumerate("xyz")]
            m.data = xyz.tobytes()
            key = (1000 + k, 0)
            for _ in range(3):
                pub.publish(m)
                t1 = time.time()
                while key not in got and time.time() - t1 < 2.0:
                    rclpy.spin_once(n, timeout_sec=0.05)
                if key in got:
                    break
            if key not in got:
                res.append({"file": os.path.basename(f), "error": "no /scan from the real node"}); continue
            real = np.asarray(got[key].ranges, np.float32)
            mine = port.ranges(xyz)
            both_inf = np.isinf(real) & np.isinf(mine)
            fin = np.isfinite(real) & np.isfinite(mine)
            with np.errstate(invalid="ignore"):
                diff = np.abs(real - mine)
            mism = (~both_inf) & ~(fin & (diff <= 1e-6))
            res.append({"file": os.path.basename(f), "points": int(len(xyz)), "rays": int(len(real)), "finite_rays": int(np.isfinite(real).sum()),
                        "mismatched_rays": int(mism.sum()), "max_abs_diff_finite": float(diff[fin].max()) if fin.any() else 0.0,
                        "len_equal": len(real) == len(mine), "frame": got[key].header.frame_id,
                        "meta_equal": [bool(x) for x in [round(got[key].angle_min, 7) == round(float(port.angle_min), 7), round(got[key].angle_increment, 9) == round(float(port.angle_inc), 9),
                                       np.float32(got[key].range_min) == np.float32(port.range_min), np.float32(got[key].range_max) == np.float32(port.range_max),
                                       got[key].header.frame_id == port.target_frame]]})
            frames += 1
        ok = [r for r in res if "error" not in r]
        out = {"real_node": "ros-jazzy-pointcloud-to-laserscan 2.0.2 (Spark), params configs/nav2/go2/scan.yaml, static TFs from launch_desc",
               "port": "crossbot/pilot/laser_projection.py", "clouds": len(files), "compared": len(ok),
               "rays_total": int(sum(r["rays"] for r in ok)), "finite_rays_total": int(sum(r["finite_rays"] for r in ok)),
               "mismatched_rays_total": int(sum(r["mismatched_rays"] for r in ok)),
               "max_abs_diff_finite_m": max([r["max_abs_diff_finite"] for r in ok] or [None]),
               "all_meta_equal": all(all(r["meta_equal"]) and r["len_equal"] for r in ok), "frames": res,
               "source_clouds": "pilot_20261112_live7b_nav lidar/go2_l1 (every 12th rotor scan, sensor frame utlidar_lidar)"}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "frames"}))
        n.destroy_node(); rclpy.shutdown()
    finally:
        try:
            os.killpg(lp.pid, signal.SIGINT); lp.wait(timeout=10)
        except Exception:
            os.killpg(lp.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
