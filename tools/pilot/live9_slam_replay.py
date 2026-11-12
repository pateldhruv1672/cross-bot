#!/usr/bin/env python3
"""Offline slam_toolbox replay of live9 (go2nav diagnosis; no simulator). Feeds the recorded L1 scans (through the same
laptop LaserScan port that ran live) and the reconstructed leg-odometry stand-in (LegOdometry algorithm on the recorded
body twist) into the real slam_toolbox with the live params, on an isolated domain, at live-like speed, and records map->odom."""
import json, math, sys, time, zipfile, io
import numpy as np
sys.path.insert(0, '/home/digital-twin-admin/Dhruv/wt/pilot-exploration')
from crossbot.pilot.laser_projection import CloudToScan
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TransformStamped
from builtin_interfaces.msg import Time
D = '/home/digital-twin-admin/Dhruv/data/go2nav_l9diag/'
inp = json.load(open(D + 'replay_inputs.json')); O = np.array(inp['odom']); stamps = {int(k): v for k, v in inp['stamps'].items()}
zf = zipfile.ZipFile(D + 'scans_b.zip'); c2s = CloudToScan.for_robot('go2')
out = sys.argv[1]; rate = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
MODE = sys.argv[3] if len(sys.argv) > 3 else 'dr'       # dr: odom->base_footprint from LegOdometry; ekf: /odom + /imu into the real EKF
ST = np.array(inp.get('states', []))
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
SC = (1.03, 0.98, 1.02)
def T(t):
    ns = int(round(t * 1e9)); return Time(sec=ns // 1000000000, nanosec=ns % 1000000000)
rclpy.init(); n = rclpy.create_node('live9_replay', parameter_overrides=[])
pc = n.create_publisher(Clock, '/clock', 10); pt = n.create_publisher(TFMessage, '/tf', 100)
ps = n.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
po = n.create_publisher(Odometry, '/odom', 20); pi = n.create_publisher(Imu, '/imu', 20)
from rclpy.qos import QoSProfile, DurabilityPolicy
pst = n.create_publisher(TFMessage, '/tf_static', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
def st_tf(p, c, x, y, z):
    tr = TransformStamped(); tr.header.frame_id = p; tr.child_frame_id = c
    tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = x, y, z; tr.transform.rotation.w = 1.0; return tr
pst.publish(TFMessage(transforms=[st_tf('base_footprint', 'base_link', 0.0, 0.0, 0.32), st_tf('base_link', 'imu', -0.02557, 0.0, 0.04232)]))
rec = []
def on_tf(m):
    for tr in m.transforms:
        if tr.header.frame_id == 'map' and tr.child_frame_id == 'odom':
            q = tr.transform.rotation
            rec.append((tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9, tr.transform.translation.x, tr.transform.translation.y,
                        math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), t_sim))
n.create_subscription(TFMessage, '/tf', on_tf, 100)
t_sim = float(O[0, 0]); t_end = float(O[-1, 0]); dt = 0.005; next_tf = t_sim; pending = sorted(stamps.items(), key=lambda kv: kv[1])
w0 = time.time(); t0 = t_sim; sent = 0
while t_sim < t_end:
    c = Clock(); c.clock = T(t_sim); pc.publish(c)
    if t_sim >= next_tf and MODE == 'ekf':
        i = min(np.searchsorted(ST[:, 0], t_sim), len(ST) - 1); s_ = ST[i]
        o = Odometry(); o.header.stamp = T(t_sim); o.header.frame_id = 'odom'; o.child_frame_id = 'base_footprint'
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = s_[1] * SC[0], s_[2] * SC[1], s_[6] * SC[2]
        cov = [0.0] * 36; cov[0] = cov[7] = 0.02 ** 2; cov[35] = 0.03 ** 2; cov[14] = cov[21] = cov[28] = 1e3; o.twist.covariance = cov
        po.publish(o)
        im = Imu(); im.header.stamp = T(t_sim); im.header.frame_id = 'imu'; im.orientation_covariance[0] = -1.0
        im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z = float(s_[4]), float(s_[5]), float(s_[6])
        im.linear_acceleration.x, im.linear_acceleration.y, im.linear_acceleration.z = float(s_[7]) * 9.81, float(s_[8]) * 9.81, float(s_[9]) * 9.81
        pi.publish(im); next_tf += 0.02
    elif t_sim >= next_tf:
        i = min(np.searchsorted(O[:, 0], t_sim), len(O) - 1)
        tr = TransformStamped(); tr.header.stamp = T(t_sim); tr.header.frame_id = 'odom'; tr.child_frame_id = 'base_footprint'
        tr.transform.translation.x, tr.transform.translation.y = float(O[i, 1]), float(O[i, 2])
        tr.transform.rotation.z, tr.transform.rotation.w = math.sin(O[i, 3] / 2), math.cos(O[i, 3] / 2)
        pt.publish(TFMessage(transforms=[tr])); next_tf += 0.02
    while pending and pending[0][1] + 0.085 <= t_sim:
        k, s = pending.pop(0)
        xyz = np.load(io.BytesIO(zf.read('%06d.npz' % k)))['xyz']
        ps.publish(c2s.to_msg(LaserScan, xyz, s)); sent += 1
    rclpy.spin_once(n, timeout_sec=0)
    t_sim += dt
    lag = (t_sim - t0) / rate - (time.time() - w0)
    if lag > 0: time.sleep(lag)
for _ in range(50): rclpy.spin_once(n, timeout_sec=0.02)
json.dump({'map_odom': rec, 'scans_sent': sent, 'rate': rate}, open(out, 'w'))
print(json.dumps({'scans_sent': sent, 'map_odom_msgs': len(rec)}))
