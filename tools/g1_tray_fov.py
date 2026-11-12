"""Head D435i whole-tray visibility vs standoff (geometry only, no simulator).

Projects the flat-tray corners (floor underside and rim tops) through the colour camera of the torso-mounted D435i and
prints, per tray-centre distance in torso_link, the image extent and the worst margin to the image border (negative =
cut). The camera pose comes from URDF FK at the GR00T default posture; --extra-pitch adds the forward lean measured in
simulation (dev20 recorded camera: 54.3 deg below horizontal while holding = URDF 47.6 + 6.7 deg).

    python tools/g1_tray_fov.py [--extra-pitch 6.7] [--tray-z -0.005]
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossbot.robots.g1 import model as M  # noqa: E402
from crossbot.robots.g1 import tray as TR  # noqa: E402
from crossbot.robots.g1.wbc import Gr00tLowerBody  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--extra-pitch", type=float, default=0.0, help="additional forward pitch of the torso/camera (deg)")
ap.add_argument("--tray-z", type=float, default=0.02 - 0.025, help="tray underside z in torso_link (on the stand: -0.005)")
a = ap.parse_args()
mdl = M.default_model()
q = dict(zip(M.BODY_JOINTS, list(Gr00tLowerBody.DEFAULT_ANGLES) + [0.0] * 14))
T_tl = mdl.transform("torso_link", "d435_link", q)
R_lo = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)      # optical x right, y down, z forward in d435_link
p = math.radians(a.extra_pitch)
Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
T_to = np.eye(4); T_to[:3, :3] = Ry @ T_tl[:3, :3] @ R_lo; T_to[:3, 3] = Ry @ T_tl[:3, 3]
W, H = 848, 480
f = (W / 2) / math.tan(math.radians(69.0 / 2))                    # d435i_profile.json colour HFOV
S = TR.FLAT_TRAY
fwd = T_to[:3, 2]
print(f"camera in torso {np.round(T_to[:3, 3], 3).tolist()}, optical axis {math.degrees(math.asin(-fwd[2])):.1f} deg below horizontal")
Ti = np.linalg.inv(T_to)
print("tray_x  u_min  u_max  v_min  v_max  margin_px")
for cx in np.arange(0.30, 0.701, 0.025):
    P = np.array([[cx + sx * S.depth_x / 2, sy * S.length_y / 2, a.tray_z + z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, S.height)])
    Q = P @ Ti[:3, :3].T + Ti[:3, 3]
    u, v = f * Q[:, 0] / Q[:, 2] + W / 2, f * Q[:, 1] / Q[:, 2] + H / 2
    m = min(u.min(), W - u.max(), v.min(), H - v.max())
    print(f"{cx:5.3f} {u.min():6.0f} {u.max():6.0f} {v.min():6.0f} {v.max():6.0f} {m:8.0f}")
