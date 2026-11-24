"""Bimanual xArm7 work cell: table, pedestals, two official UFactory xArm7 + xArm gripper assets, three D435i rigs."""
import json, math
import os as _os_env
from pathlib import Path
import numpy as np
from pxr import UsdGeom, UsdPhysics, UsdLux, PhysxSchema, Gf, Sdf

ROOT = Path(__file__).resolve().parent
# CROSSBOT_SETUP=<file> selects a materialized setup variant (e.g. a base-spacing level) so Isaac, the cuRobo planner and
# the recorder read identical content; same loader as crossbot.experiments.base_spacing.load_setup.
import sys as _sys0
if str(ROOT) not in _sys0.path:
    _sys0.path.insert(0, str(ROOT))
from crossbot.experiments.base_spacing import load_setup as _load_setup
SETUP = _load_setup(ROOT)
SETUP_SOURCE = _os_env.environ.get('CROSSBOT_SETUP') or str(ROOT / 'setup.json')
ARM_USD = str(ROOT / 'assets/ufactory/xarm7/xarm7.usd')
TCP_IN_GRIPPER_BASE = np.array([0.0, 0.0, 0.172])   # link_tcp in xarm_gripper_base_link (xarm_gripper.urdf joint_tcp)

# Real-to-sim: a measured bench calibration (crossbot.sim2real.handeye output) overrides the photo-estimated arm
# bases and camera poses. Set CROSSBOT_CALIBRATION=<file> or setup.json "calibration_file". None = placeholders.
import os as _os, sys as _sys
_sys.path.insert(0, str(ROOT))
from crossbot.sim2real import twin_sync as _twin_sync
_cal_path = _os.environ.get('CROSSBOT_CALIBRATION') or SETUP.get('calibration_file')
CALIBRATION = _twin_sync.load(str(ROOT / _cal_path) if _cal_path and not _os.path.isabs(_cal_path) else _cal_path)
SETUP['calibration_id'] = CALIBRATION['id'] if CALIBRATION else 'none (photo placeholders)'


def quat_from_yaw(deg):
    h = math.radians(deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def look_quat(forward, up_hint):
    """Quaternion (w,x,y,z) of a USD camera (looks along local -Z, image-up = local +Y) looking along `forward`."""
    f = np.asarray(forward, float); f /= np.linalg.norm(f)
    z = -f
    u = np.asarray(up_hint, float)
    if abs(np.dot(u / np.linalg.norm(u), z)) > 0.98:
        u = np.array([1.0, 0, 0])
    x = np.cross(u, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = Gf.Matrix3d(*x, *y, *z)   # rows = basis vectors -> transpose of rotation
    q = Gf.Matrix3d(m.GetTranspose()).ExtractRotation().GetQuat() if hasattr(Gf.Matrix3d, 'ExtractRotation') else None
    R = np.stack([x, y, z], axis=1)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    v = [0.0, 0.0, 0.0]; v[i] = s / 4; v[j] = (R[j, i] + R[i, j]) / s; v[k] = (R[k, i] + R[i, k]) / s
    return ((R[k, j] - R[j, k]) / s, *v)


def _box(stage, path, size, pos, color, collide=True):
    c = UsdGeom.Cube.Define(stage, path); c.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(c); api.SetTranslate(Gf.Vec3d(*pos)); api.SetScale(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide: UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def build(stage, root='/World', shared=True):
    """Work cell under `root` (default '/World', the single-station layout). `shared` also creates what one stage needs
    once: /World, physics scene, dome/key light and floor. Multi-table data generation (tools/datagen/multitable.py)
    builds several cells under /World/envs/env_<i> (an Xform carrying the table offset) with shared=True only for the
    first one; every cell keeps the station frame locally."""
    UsdGeom.SetStageMetersPerUnit(stage, 1.0); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, '/World'); stage.SetDefaultPrim(world.GetPrim())
    if not shared:
        return _build_cell(stage, root)
    ps = UsdPhysics.Scene.Define(stage, '/World/physicsScene')
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); ps.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim()); px.CreateTimeStepsPerSecondAttr(SETUP['rates']['physics_hz'])
    px.CreateEnableCCDAttr(True); px.CreateSolverTypeAttr('TGS')
    UsdLux.DomeLight.Define(stage, '/World/Dome').CreateIntensityAttr(float(SETUP.get('lighting', {}).get('dome', 450)))
    key = UsdLux.DistantLight.Define(stage, '/World/Key'); key.CreateIntensityAttr(float(SETUP.get('lighting', {}).get('key', 1200))); key.CreateAngleAttr(1.0)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-35, 15, 0))
    t = SETUP['table']; top = t['top_height']
    _box(stage, '/World/Floor', (8, 8, 0.02), (0, 0, -0.01), (0.32, 0.33, 0.35))
    return _build_cell(stage, root)


def _build_cell(stage, root):
    t = SETUP['table']; top = t['top_height']
    _box(stage, f'{root}/Table/Top', t['size'], (0, 0, top - t['size'][2] / 2), (0.62, 0.45, 0.27))
    for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        _box(stage, f'{root}/Table/Leg{i}', (0.06, 0.06, top - t['size'][2]),
             (sx * (t['size'][0] / 2 - 0.06), sy * (t['size'][1] / 2 - 0.06), (top - t['size'][2]) / 2), (0.25, 0.25, 0.27))
    arms = {}
    for side, cfg in SETUP['arms'].items():
        bx, by = cfg['base_xy']; ph = float(cfg.get('pedestal_height', 0.0))
        if ph > 0:   # optional riser; the real bench has none (arm bases on the table top)
            ped = UsdGeom.Cylinder.Define(stage, f'{root}/{side}_pedestal'); ped.CreateRadiusAttr(0.075); ped.CreateHeightAttr(ph)
            UsdGeom.XformCommonAPI(ped).SetTranslate(Gf.Vec3d(bx, by, top + ph / 2)); ped.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.76, 0.78)])
            UsdPhysics.CollisionAPI.Apply(ped.GetPrim())
        arm = stage.DefinePrim(f'{root}/{side}', 'Xform')
        arm.GetReferences().AddReference(ARM_USD)
        xf = UsdGeom.Xformable(arm); xf.ClearXformOpOrder()
        cal = CALIBRATION['arms'].get(side) if CALIBRATION else None
        if cal:   # measured base pose
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, cal['pos'])))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, cal['quat'])))
        else:
            xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, top + ph))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_from_yaw(cfg['yaw_deg'])))
        arms[side] = f'{root}/{side}'
    return arms


def camera_poses(root='/World'):
    """(parent path, local translation, local quat wxyz) for each rig (parents under `root`, see build)."""
    out = {}
    for name, c in SETUP['cameras'].items():
        cal = CALIBRATION['cameras'].get(name) if CALIBRATION else None
        if cal:   # measured pose (optical frame converted to the USD camera frame in twin_sync)
            parent = root if cal['parent'] == 'world' else f"{root}/{cal['parent'].split('/')[0]}/gripper/xarm_gripper_base_link"
            out[name] = (parent, cal['pos'], tuple(cal['quat']))
            continue
        if c['parent'] == 'world':
            fwd = np.subtract(c['look_at'], c['pos'])
            out[name] = (root, c['pos'], look_quat(fwd, c['up_hint']))
        else:
            side = c['parent'].split('/')[0]
            parent = f'{root}/{side}/gripper/xarm_gripper_base_link'
            out[name] = (parent, c['pos'], look_quat(c['forward'], c['up']))
    return out


def add_wrist_hardware(stage, root='/World'):
    """Visual-only UFactory camera-stand tab and D435i body on each gripper base (no collision, no mass)."""
    for name, c in SETUP['cameras'].items():
        m = c.get('mount')
        if not m: continue
        side = c['parent'].split('/')[0]; parent = f'{root}/{side}/gripper/xarm_gripper_base_link'
        r = np.asarray(m['radial_axis'], float); t = np.cross([0, 0, 1], r)
        def place(path, radial, tang, axial, size_r, size_t, size_a, color):
            cube = UsdGeom.Cube.Define(stage, path); cube.CreateSizeAttr(1.0)
            p = radial * r + tang * t + np.array([0, 0, axial])
            sz = np.abs(size_r * r) + np.abs(size_t * t) + np.array([0, 0, size_a])
            api = UsdGeom.XformCommonAPI(cube); api.SetTranslate(Gf.Vec3d(*map(float, p))); api.SetScale(Gf.Vec3f(*map(float, sz)))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        th = m['plate_thickness_m']; h = m['hole_line_radial_m']
        place(f'{parent}/stand_tab_{name}', 0.053, 0.0, th / 2, 0.0455, 0.062, th, (0.12, 0.12, 0.13))
        front = th + m['camera_back_to_depth_origin_m'] - 0.0006   # body face stops just behind the optical origin
        place(f'{parent}/d435i_body_{name}', h, 0.0, (th + front) / 2, 0.025, 0.090, front - th, (0.20, 0.20, 0.22))


def add_block(stage, path, size, pos, color, mass=0.05):
    c = _box(stage, path, (size, size, size), pos, color)
    UsdPhysics.RigidBodyAPI.Apply(c.GetPrim()); UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(mass)
    return c
