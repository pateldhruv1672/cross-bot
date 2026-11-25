"""Diagnose a camera-mount transform (translation + orientation) against a
parent prim by testing several candidates in one Isaac Sim launch and
reporting each one's rendered mean brightness. Isaac Sim cameras look down
their own local -Z by default (identity orientation); a camera parented at a
link's origin with no rotation commonly looks straight into that link's own
mesh, producing pure-black frames that are otherwise indistinguishable from a
missing-light or wrong-camera-key bug. A candidate's mean_brightness near 0.00
means it's still embedded in/facing into solid geometry; a real, non-trivial
value means it found a genuine line of sight.

This is how the current xarm_left_wrist mount in
configs/camera_mounts.validated.json was derived (not guessed). Adapt
PARENT_PRIM and CANDIDATES below to diagnose a different link.

Run with Isaac Sim's own python, e.g.:
    /c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe tools/cam_mount_diag.py
"""
import argparse
import io

import numpy as np
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--parent-usd", default="Isaac/Robots/Ufactory/xarm7/xarm7.usd")
parser.add_argument("--parent-prim-root", default="/World/xarm_left")
parser.add_argument("--parent-link", default="gripper/xarm_gripper_base_link")
parser.add_argument("--offset", type=float, default=0.20, help="Standoff distance (m) to test in +/- each axis")
parser.add_argument("--out-dir", default=".", help="Directory to save candidate PNGs into")
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
asset_root = get_assets_root_path()
add_reference_to_stage(usd_path=asset_root + "/" + args.parent_usd, prim_path=args.parent_prim_root)
world.reset()

parent = args.parent_prim_root + "/" + args.parent_link
o = args.offset
candidates = [
    ("id_pz", [0, 0, o], [0, 0, 0]), ("flipY_pz", [0, 0, o], [0, 180, 0]), ("flipX_pz", [0, 0, o], [180, 0, 0]),
    ("id_nz", [0, 0, -o], [0, 0, 0]), ("flip_nz", [0, 0, -o], [0, 180, 0]),
    ("id_px", [o, 0, 0], [0, 0, 0]), ("flip_px", [o, 0, 0], [0, 180, 0]),
    ("id_nx", [-o, 0, 0], [0, 0, 0]), ("flip_nx", [-o, 0, 0], [0, 180, 0]),
]

cams = {}
for name, trans, euler_deg in candidates:
    quat_xyzw = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    cam = Camera(prim_path=parent + "/diag_" + name, name="diag_" + name,
                 translation=np.asarray(trans, dtype=float), orientation=quat_wxyz,
                 resolution=(640, 480), frequency=30)
    world.scene.add(cam)
    cam.initialize()
    cams[name] = cam

for _ in range(30):
    world.step(render=True)

for name, cam in cams.items():
    img = cam.get_rgba()
    if img is None:
        print(name, "NONE")
        continue
    arr = np.uint8(img[..., :3])
    print(f"{name}: mean_brightness={arr.mean():.2f}")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    with open(f"{args.out_dir}/diag_{name}.png", "wb") as f:
        f.write(buf.getvalue())

simulation_app.close()
