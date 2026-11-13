"""Live ROS 2 stream of the three simulated D435i cameras on the bimanual xArm7 cell.
Reuses the d435i_sim publisher conventions (RealSense-style topics, 16UC1 depth in mm, aligned depth, camera_info,
coloured point clouds). Wrist cameras move with the arms, so their TF is published every frame on /tf."""
import argparse, json, math, signal, sys, time, traceback
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--fps', type=float, default=10.0)
ap.add_argument('--cloud-stride', type=int, default=4)
ap.add_argument('--duration', type=float, default=0)
a, _ = ap.parse_known_args()
# Issue #68: refuse launch below the pre-registered free-VRAM threshold and sample VRAM every 5 s beside the run logs.
from crossbot.sim import vram_guard
VRAM_GUARD = vram_guard.enforce('perception_camera_stream')
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'width': 1600, 'height': 900, 'renderer': 'RaytracedLighting'})
import numpy as np, omni.usd, omni.timeline
from pxr import UsdGeom, Gf
from isaacsim.core.experimental.utils.app import enable_extension
enable_extension('isaacsim.ros2.bridge'); app.update()
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage
from rosgraph_msgs.msg import Clock
from builtin_interfaces.msg import Time
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
import scene, controller as C
from d435i_rig import D435iRig, K, W, H, PROFILE
LIVE = ROOT / 'runs' / 'live'; LIVE.mkdir(parents=True, exist_ok=True)

stage = omni.usd.get_context().get_stage(); arms = scene.build(stage); scene.add_wrist_hardware(stage)
scene.add_block(stage, '/World/Block', 0.05, (0.0, 0.0, 0.926), (0.85, 0.15, 0.10))
poses = scene.camera_poses()
rigs = {n: D435iRig(stage, f'{p}/d435i_{n}', pos, q, fps=15, seed=100 + i) for i, (n, (p, pos, q)) in enumerate(poses.items())}
from isaacsim.core.utils.viewports import set_camera_view
set_camera_view(eye=[0.0, -1.9, 1.75], target=[0.0, 0.1, 1.0])
from isaacsim.core.experimental.prims import Articulation, XformPrim
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(10): app.update()
ctl = {s: C.ArmController(Articulation(p), XformPrim(f'{p}/gripper/xarm_gripper_base_link')) for s, p in arms.items()}

rclpy.init(); node = rclpy.create_node('xarm_bimanual_cameras')
pubs = {}
for n in rigs:
    for key, topic, typ in [('rgb', 'color/image_raw', Image), ('ci', 'color/camera_info', CameraInfo),
                            ('depth', 'depth/image_rect_raw', Image), ('di', 'depth/camera_info', CameraInfo),
                            ('aligned', 'aligned_depth_to_color/image_raw', Image), ('ai', 'aligned_depth_to_color/camera_info', CameraInfo),
                            ('points', 'depth/color/points', PointCloud2)]:
        pubs[(n, key)] = node.create_publisher(typ, f'/{n}/{topic}', qos_profile_sensor_data)
tf_pub = node.create_publisher(TFMessage, '/tf', 10); clock_pub = node.create_publisher(Clock, '/clock', 10)

def stamp(t):
    s = int(t); return Time(sec=s, nanosec=int((t - s) * 1e9))
def image(arr, enc, frame, ts):
    arr = np.ascontiguousarray(arr); m = Image(); m.header.stamp = ts; m.header.frame_id = frame
    m.height, m.width = arr.shape[:2]; m.encoding = enc; m.is_bigendian = 0; m.step = int(arr.strides[0]); m.data = arr.tobytes(); return m
def info(which, frame, ts):
    k = K[which]; fx, fy, cx, cy = [k[x] for x in ['fx', 'fy', 'cx', 'cy']]
    m = CameraInfo(); m.header.stamp = ts; m.header.frame_id = frame; m.width = W; m.height = H; m.distortion_model = 'plumb_bob'
    m.d = [0.] * 5; m.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]; m.r = [1., 0, 0, 0, 1., 0, 0, 0, 1.]; m.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]; return m
QX = Gf.Quatd(0.0, Gf.Vec3d(1, 0, 0))   # USD camera (-Z look, +Y up) -> ROS optical (+Z look, +Y down)
def optical_tf(prim_path, child, ts, cache):
    M = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(prim_path))
    t = M.ExtractTranslation(); q = (M.ExtractRotationQuat() * QX).GetNormalized()
    tr = TransformStamped(); tr.header.stamp = ts; tr.header.frame_id = 'world'; tr.child_frame_id = child
    tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = map(float, t)
    im = q.GetImaginary(); tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z = map(float, im); tr.transform.rotation.w = float(q.GetReal())
    Rm = np.array(Gf.Matrix3d(q.GetNormalized()).GetTranspose()) if False else None
    return tr, np.array(t), q
yy, xx = np.indices((H, W), dtype=np.float32); kd = K['depth']
rx = (xx - kd['cx']) / kd['fx']; ry = (yy - kd['cy']) / kd['fy']
def cloud_msg(f, frame, ts, stride):
    depth = f['depth_mm']; valid = depth > 0; z = depth.astype(np.float32) * 1e-3
    X = rx * z; Y = ry * z; kc = K['color']; off = PROFILE['rgb_to_depth_offset_m']
    uc = np.rint(kc['fx'] * (X - off) / np.maximum(z, 1e-3) + kc['cx']).astype(np.int32)
    vc = np.rint(kc['fy'] * Y / np.maximum(z, 1e-3) + kc['cy']).astype(np.int32)
    mask = valid & (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H)
    colors = np.zeros((H, W, 3), np.uint8); colors[mask] = f['rgb'][vc[mask], uc[mask]]
    sl = (slice(None, None, stride), slice(None, None, stride))
    xyz = np.stack([X[sl], Y[sl], z[sl]], -1); xyz[~valid[sl]] = np.nan
    cc = colors[sl].astype(np.uint32); packed = (cc[..., 0] << 16) | (cc[..., 1] << 8) | cc[..., 2]
    cl = np.empty(xyz.shape[:2], dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
    for i, fld in enumerate('xyz'): cl[fld] = xyz[..., i]
    cl['rgb'] = packed
    pm = PointCloud2(); pm.header.stamp = ts; pm.header.frame_id = frame; pm.height, pm.width = xyz.shape[:2]
    pm.fields = [PointField(name=nm, offset=i * 4, datatype=PointField.FLOAT32 if i < 3 else PointField.UINT32, count=1) for i, nm in enumerate(['x', 'y', 'z', 'rgb'])]
    pm.is_bigendian = False; pm.is_dense = False; pm.point_step = 16; pm.row_step = pm.width * 16; pm.data = cl.tobytes(); return pm
def depth_vis(d):
    v = np.clip((d.astype(np.float32) - 150) / 1200, 0, 1)
    return (np.stack([v, 1 - np.abs(v - .5) * 2, 1 - v], -1) * 255 * (d > 0)[..., None]).astype(np.uint8)

keep = True
signal.signal(signal.SIGTERM, lambda *_: globals().update(keep=False))
top = 0.90; t0 = time.monotonic(); last_wall = 0.; last_save = 0.; n_pub = 0; rates = []; status = {}
print('XARM_STREAM_READY', flush=True)
try:
    while app.is_running() and keep:
        app.update()
        t = time.monotonic() - t0
        # slow, smooth motion so the wrist views change; grippers open/close every 6 s
        tg = {'left': np.array([-0.16 + 0.07 * math.sin(0.35 * t), -0.02 + 0.08 * math.cos(0.35 * t), top + 0.16 + 0.05 * math.sin(0.7 * t)]),
              'right': np.array([0.16 - 0.07 * math.sin(0.35 * t + 1.0), -0.02 + 0.08 * math.cos(0.35 * t + 1.0), top + 0.16 + 0.05 * math.sin(0.7 * t + 1.0)])}
        grip = C.GRIPPER_OPEN if int(t / 6) % 2 == 0 else C.GRIPPER_CLOSED
        for s in ctl:
            ctl[s].grip_cmd = grip; ctl[s].step(tg[s], C.down_quat(0.0))
        if time.monotonic() - last_wall < 1.0 / a.fps:
            rclpy.spin_once(node, timeout_sec=0.); continue
        frames = {n: r.read() for n, r in rigs.items()}
        if any(f is None for f in frames.values()): continue
        last_wall = time.monotonic(); sim_t = tl.get_current_time(); ts = stamp(sim_t)
        cache = UsdGeom.XformCache(); tfs = []
        for n, r in rigs.items():
            for cam, fr in [('depth', f'{n}_depth_optical_frame'), ('color', f'{n}_color_optical_frame')]:
                tr, _, _ = optical_tf(f'{r.path}/{cam}', fr, ts, cache); tfs.append(tr)
        tf_pub.publish(TFMessage(transforms=tfs))
        for n, f in frames.items():
            df, cf = f'{n}_depth_optical_frame', f'{n}_color_optical_frame'
            pubs[(n, 'rgb')].publish(image(f['rgb'], 'rgb8', cf, ts)); pubs[(n, 'ci')].publish(info('color', cf, ts))
            pubs[(n, 'depth')].publish(image(f['depth_mm'], '16UC1', df, ts)); pubs[(n, 'di')].publish(info('depth', df, ts))
            pubs[(n, 'aligned')].publish(image(f['aligned_mm'], '16UC1', cf, ts)); pubs[(n, 'ai')].publish(info('color', cf, ts))
            pubs[(n, 'points')].publish(cloud_msg(f, df, ts, a.cloud_stride))
        clock_pub.publish(Clock(clock=ts)); rclpy.spin_once(node, timeout_sec=0.)
        n_pub += 1; rates.append(time.monotonic()); rates = rates[-60:]
        if time.monotonic() - last_save > 5:
            from PIL import Image as PI
            for n, f in frames.items():
                PI.fromarray(f['rgb']).save(LIVE / f'{n}_rgb.png'); PI.fromarray(depth_vis(f['aligned_mm'])).save(LIVE / f'{n}_depth.png')
            # TF sanity: world z of the centre depth pixel of each camera (table top is 0.90 m, block top 0.95 m)
            chk = {}
            for n, r in rigs.items():
                d = frames[n]['depth_mm']; zc = d[H // 2, W // 2] * 1e-3
                tr, tw, q = optical_tf(f'{r.path}/depth', 'x', ts, cache)
                if zc > 0:
                    Rm = np.array(Gf.Matrix4d().SetRotate(q))[:3, :3].T
                    chk[n] = [round(float(v), 3) for v in tw + Rm @ np.array([0., 0., zc])]
            status = {'frames': n_pub, 'publish_hz': round((len(rates) - 1) / (rates[-1] - rates[0]), 2) if len(rates) > 1 else 0,
                      'sim_time': round(sim_t, 2), 'valid_depth': {n: round(float((f['depth_mm'] > 0).mean()), 3) for n, f in frames.items()},
                      'centre_pixel_world_xyz': chk, 'gripper': 'open' if grip == C.GRIPPER_OPEN else 'closed', 'updated': time.time()}
            (LIVE / 'status.json').write_text(json.dumps(status, indent=1)); print('XARM_STREAM ' + json.dumps(status), flush=True); last_save = time.monotonic()
        if a.duration and time.monotonic() - t0 > a.duration: break
except BaseException:
    traceback.print_exc(); raise
finally:
    tl.stop(); node.destroy_node(); rclpy.shutdown(); app.close()
