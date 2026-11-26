import math
import numpy as np
from crossbot.perception import tray_tilt as TT


def _K():
    return np.array([[616.9, 0, 424.0], [0, 616.9, 240.0], [0, 0, 1.0]])


def test_synthetic_tilted_plane_with_mugs():
    K = _K(); w, h = 848, 480
    # camera 0.5 m above a plane, looking straight down (optical z = -torso z)
    T_to = np.eye(4); T_to[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]]); T_to[:3, 3] = [0.3, 0, 0.5]
    roll = math.radians(4.0)
    n = np.array([0.0, -math.sin(roll), math.cos(roll)])          # plane through (0.3,0,0) tilted 4 deg about x
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    R, o = T_to[:3, :3], T_to[:3, 3]
    dw = rays @ R.T
    tt = -((o - np.array([0.3, 0, 0])) @ n) / (dw @ n)
    depth = tt.copy()                                               # optical z = t because ray z component is 1
    depth[200:260, 380:440] -= 0.08                                 # a mug 8 cm above the tray
    rng = np.random.default_rng(0); depth += rng.normal(0, 0.001, depth.shape)
    T_pred = np.eye(4); T_pred[:3, 3] = [0.3, 0, 0.0]
    s = TT.CameraTiltSensor(K, 0.329 / 2, 0.448 / 2, 0.0)
    est = s.update(0.0, np.zeros((h, w, 3), np.uint8), depth, T_to, np.eye(3), T_pred)
    assert est is not None and est.ok
    assert abs(math.degrees(est.rp_heading[0]) - 4.0) < 0.3 and abs(math.degrees(est.rp_heading[1])) < 0.3
    assert est.above_frac > 0.01                                    # mug points rejected as above the plane
    assert s.update(0.01, None, depth, T_to, np.eye(3), T_pred) is None   # rate limited
    assert s.update(0.2, None, depth, T_to, np.eye(3), T_pred) is None    # stale (identical) frame dropped
    assert s.n_stale == 1


def test_fuser_bias_and_stale_camera():
    f = TT.TiltFuser(gain=1.0, max_age_s=0.5)
    for i in range(10):
        f.add_fk(0.02 * i, [0.0, 0.0])
    f.add_camera(0.1, [0.05, -0.02], True, now=0.18)
    assert np.allclose(f.fused(0.2, [0.0, 0.0]), [0.05, -0.02])
    f.add_camera(0.0, [0.5, 0.5], True, now=1.0)                    # too old: rejected
    assert f.n_rejected == 1
