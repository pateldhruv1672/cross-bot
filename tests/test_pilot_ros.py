"""Pilot ROS bridge logic (no rclpy needed): /cmd_vel gate, leg-odometry stand-in, Go2 scan re-cutting."""
import math

import numpy as np
import pytest

from crossbot.pilot import ros_io as RI


def test_cmd_vel_gate_clamps_and_times_out():
    g = RI.CmdVelGate(timeout_s=0.5)
    assert g.command("go2", 0.0) is None
    g.set("go2", 2.0, -1.0, 3.0, t=1.0)
    c = g.command("go2", 1.2)
    assert (c["vx"], c["vy"], c["wz"]) == (0.60, -0.30, 1.0) and g.clamped == 1
    assert g.command("go2", 1.51) is None                     # stale: robot stands
    assert g.command("go2", 0.9) is None                      # message from the future (clock reset) is ignored
    g.set("g1", -1.0, 0.1, -0.1, t=2.0)
    assert g.command("g1", 2.0)["vx"] == -0.25
    assert not g.set("go2", float("nan"), 0, 0, t=3.0) and g.rejected == 1
    with pytest.raises(ValueError):
        g.set("xarm", 0, 0, 0, t=0)


def test_leg_odometry_integrates_scaled_twist():
    o = RI.LegOdometry(scale=(1.0, 1.0, 1.0))
    t = 0.0
    for _ in range(100):                                      # 1 s straight at 0.5 m/s
        o.update(t, (0.5, 0.0), 0.0); t += 0.01
    assert abs(o.x - 0.495) < 1e-6 and abs(o.y) < 1e-9
    for _ in range(int(round(math.pi / 2 / 0.01 / 1.0))):     # quarter turn at 1 rad/s, 0.5 m/s: arc
        o.update(t, (0.5, 0.0), 1.0); t += 0.01
    assert abs(o.yaw - math.pi / 2) < 0.02 and o.y > 0.3
    s = RI.LegOdometry(scale=RI.ODOM_SCALE["go2"]).update(0.0, (1.0, 1.0), 1.0)
    assert s.twist == pytest.approx((1.03, 0.98, 1.02))


def test_rechunk_go2_scans_to_15hz():
    pytest.importorskip("crossbot.sensors.ros_contract")
    ir = pytest.importorskip("crossbot.sensors.isaac_rig")
    rc = RI.Rechunk(1.0 / 15.0)
    out = []
    for k in range(5):                                        # five 10 Hz scans, 2000 points spread over 100 ms
        n = 2000
        off = np.linspace(0, 99e6, n).astype(np.int64)
        scan = ir.LidarScan(np.random.rand(n, 3).astype(np.float32), off, np.zeros(n, np.int32), int(k * 1e8), "utlidar_lidar")
        out += rc.feed([scan])
    assert len(out) == 7                                      # 0.5 s of points -> chunks ending before 0.499 s
    for c in out:
        assert c.frame_id == "utlidar_lidar" and c.t_offset_ns.min() >= 0 and c.t_offset_ns.max() < 1e9 / 15 + 1
        assert 1250 <= len(c.xyz) <= 1420                     # ~1,333 points per 66.7 ms chunk
    assert [c.stamp_ns for c in out] == [int(round(i / 15.0 * 1e9)) for i in range(7)]


def test_compressed_depth_roundtrip_and_header():
    pytest.importorskip("cv2")
    d = (np.random.rand(48, 64) * 6000).astype(np.uint16)
    b = RI.encode_compressed_depth(d)
    import struct
    assert struct.unpack("<iff", b[:12]) == (1, 0.0, 0.0)            # compressed_depth_image_transport ConfigHeader, PNG
    assert np.array_equal(RI.decode_compressed_depth(b), d)            # lossless mm
    rgb = np.zeros((48, 64, 3), np.uint8); rgb[..., 0] = 200
    import cv2
    back = cv2.imdecode(np.frombuffer(RI.encode_jpeg_rgb(rgb), np.uint8), cv2.IMREAD_COLOR)
    assert back[..., 2].mean() > 180 and back[..., 0].mean() < 30      # jpeg holds BGR: red stays red


def test_throttle_latest_only():
    th = RI.Throttle(2.0)
    assert th.offer(0.0, "a") and not th.offer(0.2, "b") and th.offer(0.5, "c")
    assert th.take() == (0.5, "c") and th.take() is None
    assert (th.offered, th.accepted) == (3, 2)


def test_quaternion_from_rotation():
    for yaw in (0.0, 1.0, -2.5, math.pi):
        R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        w, x, y, z = RI._quat_wxyz(R)
        a = 2 * math.atan2(z, w)
        assert abs(math.atan2(math.sin(a - yaw), math.cos(a - yaw))) < 1e-9 and abs(x) + abs(y) < 1e-12
