"""Scan-link probe: where do scans get lost between the simulator and slam_toolbox? (live6 diagnosis, Refs #8 #10)

Spark side (ROS 2 node, run alongside Nav2):
    /usr/bin/python3 -m crossbot.nav_stack.scan_link_probe --out runs/live/<run>/scan_link.json [--cloud-topic /utlidar/cloud]
records, per message, the header stamp, the Spark wall time and the latest /clock at reception for the lidar cloud,
/scan (pointcloud_to_laserscan) and slam_toolbox's map->odom (stamp - transform_timeout = the newest scan slam_toolbox
took; requires restamp_tf false), plus /clock itself, scan_guard/state transitions and /cmd_vel, and the QoS of every
publisher/subscriber on those topics. On exit (SIGINT / --duration) it writes the raw arrays (.npz) and a summary.

The laptop pilot writes the publish side (<pilot run>/ros_cloud_pub.jsonl, crossbot/pilot/ros_io.py). analyze()
joins both by header stamp and attributes every gap in slam_toolbox's input to the first stage where it appears:
  sim_not_publishing  - no cloud was published in the gap (renderer / lidar fetch / rechunker)
  transport           - clouds were published but did not reach the Spark (DDS over Tailscale)
  laserscan           - clouds arrived but no /scan was produced (pointcloud_to_laserscan / its TF filter)
  slam_consumption    - /scan was produced but slam_toolbox took none (its TF message filter, a blocked callback)
Lag is in sim seconds (receipt /clock - stamp); laptop and Spark wall clocks are not synchronised, so only the
relative one-way wall delay (minus its minimum) is reported.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def stream_stats(stamps: Sequence[float], recv_sim: Optional[Sequence[float]] = None, gap_s: float = 0.5) -> Dict:
    s = np.sort(np.asarray(stamps, float))
    out = {"messages": int(len(s))}
    if len(s) >= 2:
        g = np.diff(s)
        span = float(s[-1] - s[0])
        out.update(rate_hz=round((len(s) - 1) / span, 2) if span > 0 else None, max_gap_s=round(float(g.max()), 3),
                   gap_p99_s=round(float(np.percentile(g, 99)), 3), gaps_over=int((g > gap_s).sum()), gap_threshold_s=gap_s)
    if recv_sim is not None and len(recv_sim) == len(stamps) and len(stamps):
        lag = np.asarray(recv_sim, float) - np.asarray(stamps, float)
        out.update(lag_p50_s=round(float(np.median(lag)), 3), lag_p99_s=round(float(np.percentile(lag, 99)), 3),
                   lag_max_s=round(float(lag.max()), 3))
    return out


def gaps(stamps: Sequence[float], thr: float) -> List[tuple]:
    s = np.sort(np.asarray(stamps, float))
    if len(s) < 2:
        return []
    d = np.diff(s)
    return [(float(s[i]), float(s[i + 1])) for i in np.nonzero(d > thr)[0]]


def _any_in(stamps: np.ndarray, a: float, b: float, margin: float) -> bool:
    return bool(np.any((stamps > a + margin) & (stamps < b - margin)))


def attribute_gaps(slam: Sequence[float], scan: Sequence[float], cloud_recv: Sequence[float],
                   cloud_pub: Optional[Sequence[float]], thr: float = 0.5, margin: float = 0.02) -> List[Dict]:
    """Every gap > thr in slam_toolbox's input -> the first pipeline stage that already has it."""
    sc, cr = np.asarray(scan, float), np.asarray(cloud_recv, float)
    cp = None if cloud_pub is None else np.asarray(cloud_pub, float)
    out = []
    for a, b in gaps(slam, thr):
        if cp is not None and not _any_in(cp, a, b, margin):
            stage = "sim_not_publishing"
        elif not _any_in(cr, a, b, margin):
            stage = "transport" if cp is not None else "transport_or_sim (no publish log)"
        elif not _any_in(sc, a, b, margin):
            stage = "laserscan"
        else:
            stage = "slam_consumption"
        out.append({"from": round(a, 3), "to": round(b, 3), "gap_s": round(b - a, 3), "stage": stage,
                    "clouds_published": None if cp is None else int(((cp > a + margin) & (cp < b - margin)).sum()),
                    "clouds_received": int(((cr > a + margin) & (cr < b - margin)).sum()),
                    "scans": int(((sc > a + margin) & (sc < b - margin)).sum())})
    return out


def analyze(rec: Dict, pub_log: Optional[List[Dict]] = None, thr: float = 0.5) -> Dict:
    """rec: arrays from the probe (see Probe.arrays); pub_log: laptop ros_cloud_pub.jsonl records."""
    clk_s, clk_w = np.asarray(rec.get("clock_sim", []), float), np.asarray(rec.get("clock_wall", []), float)
    rtf = None
    if len(clk_s) > 10 and clk_w[-1] > clk_w[0]:
        rtf = round(float((clk_s[-1] - clk_s[0]) / (clk_w[-1] - clk_w[0])), 3)
    out = {"rtf_from_clock": rtf, "clock": stream_stats(clk_s, gap_s=0.1),
           "cloud_received": stream_stats(rec.get("cloud_stamp", []), rec.get("cloud_recv_sim"), thr),
           "scan": stream_stats(rec.get("scan_stamp", []), rec.get("scan_recv_sim"), thr),
           "slam_input": stream_stats(rec.get("slam_stamp", []), rec.get("slam_recv_sim"), thr)}
    pub = None
    if pub_log:
        pub = np.asarray([p["stamp"] for p in pub_log], float)
        out["cloud_published"] = stream_stats(pub, gap_s=thr)
        via = "cloud" if len(rec.get("cloud_stamp", [])) else "scan"     # what crossed the link (pilot lidar_mode / --no-cloud)
        recv = np.asarray(rec.get(f"{via}_stamp", []), float)
        out["transport_topic"] = via
        lost = np.setdiff1d(np.round(pub, 4), np.round(recv, 4))
        out["transport"] = {"published": int(len(pub)), "received": int(len(np.intersect1d(np.round(pub, 4), np.round(recv, 4)))),
                            "lost": int(len(lost)), "lost_fraction": round(len(lost) / max(1, len(pub)), 4)}
        # relative one-way wall delay (clocks not synchronised): receipt wall - publish wall, minus its minimum
        pw = {round(p["stamp"], 4): p["wall"] for p in pub_log}
        d = [rw - pw[round(s, 4)] for s, rw in zip(rec.get(f"{via}_stamp", []), rec.get(f"{via}_recv_wall", [])) if round(s, 4) in pw]
        if d:
            d = np.asarray(d) - min(d)
            out["transport"]["relative_wall_delay_p50_s"] = round(float(np.median(d)), 3)
            out["transport"]["relative_wall_delay_p99_s"] = round(float(np.percentile(d, 99)), 3)
            out["transport"]["relative_wall_delay_max_s"] = round(float(d.max()), 3)
        out["publish_call_s_max"] = round(max(p.get("publish_s", 0.0) for p in pub_log), 4)
    out["slam_input_gaps"] = attribute_gaps(rec.get("slam_stamp", []), rec.get("scan_stamp", []), rec.get("cloud_stamp", []), pub, thr)
    out["qos"] = rec.get("qos", {})
    return out


def main(argv=None):  # pragma: no cover - ROS node, used in the live pilot
    import argparse, signal, time
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan, PointCloud2
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cloud-topic", default="/utlidar/cloud")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--map-frame", default="map")
    ap.add_argument("--odom-frame", default="odom")
    ap.add_argument("--slam-transform-timeout", type=float, default=0.5)
    ap.add_argument("--pub-log", default="", help="laptop ros_cloud_pub.jsonl (can also be joined later with --analyze-only)")
    ap.add_argument("--duration", type=float, default=0.0, help="wall seconds, 0 = until SIGINT")
    ap.add_argument("--no-cloud", action="store_true", help="do not subscribe to the cloud: a second reader of a large topic doubles "
                    "its traffic over a unicast DDS link (live7b had p2l + this probe); transport is then measured on /scan")
    ap.add_argument("--analyze-only", default="", help="existing probe .npz: only (re)run the analysis")
    a = ap.parse_args(argv)
    if a.analyze_only:
        z = dict(np.load(a.analyze_only, allow_pickle=True))
        rec = {k: v.tolist() for k, v in z.items() if k != "qos"}
        rec["qos"] = json.loads(str(z["qos"])) if "qos" in z else {}
        pub = [json.loads(l) for l in open(a.pub_log)] if a.pub_log else None
        res = analyze(rec, pub)
        open(a.out, "w").write(json.dumps(res, indent=1)); print(json.dumps(res)[:3000])
        return
    rclpy.init()
    n = Node("scan_link_probe")
    from rclpy.parameter import Parameter
    n.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    R = {k: [] for k in ("clock_sim", "clock_wall", "cloud_stamp", "cloud_recv_sim", "cloud_recv_wall", "scan_stamp", "scan_recv_sim",
                         "scan_recv_wall", "slam_stamp", "slam_recv_sim", "cmd_t", "cmd_vx", "cmd_wz")}
    ev = []
    st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
    last = {"clock": 0.0}

    def on_clock(m):
        t = m.clock.sec + m.clock.nanosec * 1e-9
        last["clock"] = t
        R["clock_sim"].append(t); R["clock_wall"].append(time.time())

    def rec_msg(key):
        def cb(m):
            R[f"{key}_stamp"].append(st(m.header)); R[f"{key}_recv_sim"].append(last["clock"]); R[f"{key}_recv_wall"].append(time.time())
        return cb

    def on_tf(m):
        for t in m.transforms:
            if t.header.frame_id.lstrip("/") == a.map_frame and t.child_frame_id.lstrip("/") == a.odom_frame:
                s = st(t.header) - a.slam_transform_timeout
                if not R["slam_stamp"] or s != R["slam_stamp"][-1]:
                    R["slam_stamp"].append(s); R["slam_recv_sim"].append(last["clock"])

    def on_guard(m):
        d = json.loads(m.data)
        if d.get("transition"):
            ev.append(d)

    def on_cmd(m):
        R["cmd_t"].append(last["clock"]); R["cmd_vx"].append(m.linear.x); R["cmd_wz"].append(m.angular.z)
    n.create_subscription(Clock, "/clock", on_clock, QoSProfile(depth=100))
    if not a.no_cloud:
        n.create_subscription(PointCloud2, a.cloud_topic, rec_msg("cloud"), qos_profile_sensor_data)
    n.create_subscription(LaserScan, a.scan_topic, rec_msg("scan"), qos_profile_sensor_data)
    n.create_subscription(TFMessage, "/tf", on_tf, QoSProfile(depth=200))
    n.create_subscription(String, "/scan_guard/state", on_guard,
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    n.create_subscription(Twist, "/cmd_vel", on_cmd, 50)
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True)); signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    t0 = time.time()
    qos = {}
    while rclpy.ok() and not stop["now"] and (not a.duration or time.time() - t0 < a.duration):
        rclpy.spin_once(n, timeout_sec=0.05)
        if not qos and time.time() - t0 > 10:
            for tp in (a.cloud_topic, a.scan_topic, "/clock"):
                qos[tp] = {"publishers": [{"node": i.node_name, "reliability": str(i.qos_profile.reliability).split(".")[-1],
                                           "durability": str(i.qos_profile.durability).split(".")[-1], "depth": i.qos_profile.depth}
                                          for i in n.get_publishers_info_by_topic(tp)],
                           "subscribers": [{"node": i.node_name, "reliability": str(i.qos_profile.reliability).split(".")[-1],
                                            "depth": i.qos_profile.depth} for i in n.get_subscriptions_info_by_topic(tp)]}
    np.savez_compressed(a.out.replace(".json", ".npz"), qos=json.dumps(qos), **{k: np.asarray(v) for k, v in R.items()})
    rec = dict(R, qos=qos)
    pub = [json.loads(l) for l in open(a.pub_log)] if a.pub_log else None
    res = analyze(rec, pub)
    res["scan_guard_transitions"] = ev
    open(a.out, "w").write(json.dumps(res, indent=1))
    n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
