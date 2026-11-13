"""Laptop simulator node for the distributed xArm setup (RTX laptop runs Isaac Sim; DGX Spark serves the policy).

Visible Isaac window. Every control step (15 Hz of SIMULATED time, DROID rate) the node
  * reads the three D435i rigs and pairs each frame with the camera/robot pose that was actually rendered
    (camera data returned after app.update() shows the previous update: --render-lag 1, measured by tools/probe_sync.py),
  * publishes light ROS 2 topics for the Spark over Tailscale (clock, TF, joint states, camera_info, JPEG previews, status)
    and accepts /sim/command (JSON) from any ROS node,
  * optionally records an episode (full-resolution RGB, depth, aligned depth, render-time poses, joint state, actions),
  * in --mode policy, sends Cloak/openpi observations to the policy server on the Spark and executes the returned joint chunk.
Simulation time does not advance while waiting for the server, so network latency changes wall time, not the rollout.
"""
import argparse, hashlib, io, json, math, os, queue, signal, subprocess, sys, threading, time, traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'bridge' / 'config.json').read_text())
ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['demo', 'policy', 'idle'], default='demo')
ap.add_argument('--record', action='store_true', help='record an episode to --episodes-dir')
ap.add_argument('--seconds', type=float, default=20.0, help='simulated seconds per episode (0 = run until closed)')
ap.add_argument('--episodes', type=int, default=1)
ap.add_argument('--episodes-dir', default=os.path.expandvars(CFG['laptop']['episodes_dir'].replace('%USERPROFILE%', os.path.expanduser('~'))))
ap.add_argument('--control-hz', type=float, default=15.0)
ap.add_argument('--render-lag', type=int, default=1)
ap.add_argument('--preview-hz', type=float, default=2.0)
ap.add_argument('--preview-width', type=int, default=424)
ap.add_argument('--no-ros', action='store_true')
ap.add_argument('--policy-host', default=CFG['spark']['tailscale_ip'])
ap.add_argument('--policy-port', type=int, default=CFG['spark']['policy_port'])
ap.add_argument('--prompt', default='pick up the red block')
ap.add_argument('--open-loop', type=int, default=8)
ap.add_argument('--arm', default='left', choices=['left', 'right'])
ap.add_argument('--exterior', default='bird_eye')
ap.add_argument('--label', default='')
ap.add_argument('--blocking-camera', action='store_true', help='old behaviour: process depth on the render thread (for comparison)')
ap.add_argument('--no-interp', action='store_true', help='old behaviour: jump to each control target instead of interpolating per physics update')
ap.add_argument('--realtime', action='store_true', help='pace updates to wall-clock real time when the machine is faster than real time')
ap.add_argument('--camera-workers', type=int, default=3)
ap.add_argument('--cloud-stride', type=int, default=8, help='wireless point-cloud subsampling only; recordings remain full-resolution')
a, _ = ap.parse_known_args()

# Issue #68: refuse launch below the pre-registered free-VRAM threshold and sample VRAM every 5 s beside the run logs.
from crossbot.sim import vram_guard
VRAM_GUARD = vram_guard.enforce('datagen_sim_node', out_dir=os.path.join(a.episodes_dir, 'vram_guard_' + vram_guard._stamp()) if a.record else None)

from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'width': 1600, 'height': 900, 'renderer': 'RaytracedLighting'})
import numpy as np, omni.usd, omni.timeline
from pxr import UsdGeom, Gf
sys.path.insert(0, str(ROOT))
for extra in [ROOT / 'bridge' / 'local' / 'pydeps', ROOT / 'bridge' / 'local' / 'vendor']:
    if extra.exists(): sys.path.insert(0, str(extra))
import scene, controller as C
from d435i_rig import D435iRig, K, W, H, PROFILE
import alignment
from pointcloud import cloud_buffer
from PIL import Image as PI

STATUS = {'mode': a.mode, 'align_backend': alignment.BACKEND, 'render_lag': a.render_lag}
def log(*x): print('[sim_node]', *x, flush=True)

def git_rev():
    try: return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return 'unknown'

# ---------------- scene ----------------
stage = omni.usd.get_context().get_stage(); arms = scene.build(stage); scene.add_wrist_hardware(stage)
BLOCK0 = (0.0, 0.0, 0.926)
scene.add_block(stage, '/World/Block', 0.05, BLOCK0, (0.85, 0.15, 0.10))
poses = scene.camera_poses()
rigs = {n: D435iRig(stage, f'{p}/d435i_{n}', pos, q, fps=30, seed=100 + i) for i, (n, (p, pos, q)) in enumerate(poses.items())}
from isaacsim.core.utils.viewports import set_camera_view
set_camera_view(eye=[0.0, -1.9, 1.75], target=[0.0, 0.1, 1.0])
from isaacsim.core.experimental.prims import Articulation, XformPrim
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(10): app.update()
ctl = {s: C.ArmController(Articulation(p), XformPrim(f'{p}/gripper/xarm_gripper_base_link')) for s, p in arms.items()}
DOF_NAMES = {s: list(c.a.dof_names) for s, c in ctl.items()}
t_prev = tl.get_current_time(); app.update(); DT = max(tl.get_current_time() - t_prev, 1e-4)
UPDATES_PER_CONTROL = max(1, int(round(1.0 / (a.control_hz * DT))))
STATUS.update({'update_dt': round(DT, 5), 'updates_per_control': UPDATES_PER_CONTROL, 'git': git_rev()})
log('update dt', DT, 'updates/control', UPDATES_PER_CONTROL)

QX = Gf.Quatd(0.0, Gf.Vec3d(1, 0, 0))   # USD camera (-Z look, +Y up) -> optical (+Z look, +Y down)
def T_of(prim_path, cache, optical=False):
    M = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(prim_path))
    t = np.array(M.ExtractTranslation()); q = M.ExtractRotationQuat()
    if optical: q = q * QX
    q = q.GetNormalized(); R = np.array(Gf.Matrix3d(q).GetTranspose())   # Gf rows are basis vectors -> transpose
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T

def snapshot():
    """State right after an update = what the NEXT returned camera frame shows (render lag 1)."""
    cache = UsdGeom.XformCache()
    s = {'sim_time': float(tl.get_current_time()), 'cams': {}, 'q': {}, 'gripper_base': {}}
    for n, r in rigs.items():
        s['cams'][n] = {'color': T_of(f'{r.path}/color', cache, True), 'depth': T_of(f'{r.path}/depth', cache, True)}
    for side, c in ctl.items():
        s['q'][side] = c.q().copy()
        s['gripper_base'][side] = T_of(f'{arms[side]}/gripper/xarm_gripper_base_link', cache)
    return s

HIST = []; UPD_T = []
def update():
    app.update(); HIST.append(snapshot()); del HIST[:-8]
    now = time.perf_counter()
    if a.realtime and UPD_T and now - UPD_T[-1] < DT: time.sleep(DT - (now - UPD_T[-1])); now = time.perf_counter()
    UPD_T.append(now); del UPD_T[:-600]

def frame_timing():
    if len(UPD_T) < 3: return None
    iv = np.diff(np.array(UPD_T)) * 1000
    return {'update_interval_ms_median': round(float(np.median(iv)), 1), 'p95': round(float(np.percentile(iv, 95)), 1), 'max': round(float(iv.max()), 1),
            'viewport_fps': round(1000 / float(np.mean(iv)), 1), 'realtime_factor': round(DT * 1000 / float(np.mean(iv)), 3)}

def rendered_state():
    return HIST[-1 - a.render_lag] if len(HIST) > a.render_lag else HIST[0]

def rot_to_euler_xyz(R):
    """Extrinsic xyz (scipy 'xyz'): R = Rz @ Ry @ Rx."""
    return np.array([math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0])])

# ---------------- ROS 2 (lightweight topics for the Spark) ----------------
ros = None
if not a.no_ros:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension('isaacsim.ros2.bridge'); app.update()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import CameraInfo, CompressedImage, JointState, PointCloud2, PointField
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage
    from rosgraph_msgs.msg import Clock
    from builtin_interfaces.msg import Time
    from std_msgs.msg import String
    rclpy.init(); node = rclpy.create_node('xarm_sim_laptop')
    rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    P = {'clock': node.create_publisher(Clock, '/clock', 10), 'tf': node.create_publisher(TFMessage, '/tf', 10),
         'status': node.create_publisher(String, '/sim/status', rel)}
    for side in ctl: P['js_' + side] = node.create_publisher(JointState, f'/{side}/joint_states', 10)
    for n in rigs:
        P['ci_' + n] = node.create_publisher(CameraInfo, f'/{n}/color/image_preview/camera_info', qos_profile_sensor_data)
        P['im_' + n] = node.create_publisher(CompressedImage, f'/{n}/color/image_preview/compressed', qos_profile_sensor_data)
        P['pc_' + n] = node.create_publisher(PointCloud2, f'/{n}/depth/color/points', qos_profile_sensor_data)
    COMMANDS = queue.Queue()
    node.create_subscription(String, '/sim/command', lambda m: COMMANDS.put(m.data), rel)
    ros = node
    def stamp(t):
        s = int(t); return Time(sec=s, nanosec=int((t - s) * 1e9))
else:
    COMMANDS = queue.Queue()

def publish_state(st, frames, preview):
    if ros is None: return
    ts = stamp(st['sim_time'])
    tfs = []
    for n, d in st['cams'].items():
        for kind in ('color', 'depth'):
            T = d[kind]; tr = TransformStamped(); tr.header.stamp = ts; tr.header.frame_id = 'world'; tr.child_frame_id = f'{n}_{kind}_optical_frame'
            tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = map(float, T[:3, 3])
            q = Gf.Matrix3d(*T[:3, :3].T.ravel().tolist()).ExtractRotation().GetQuat()
            im = q.GetImaginary(); tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z = map(float, im); tr.transform.rotation.w = float(q.GetReal())
            tfs.append(tr)
    P['tf'].publish(TFMessage(transforms=tfs)); P['clock'].publish(Clock(clock=ts))
    for side, q in st['q'].items():
        m = JointState(); m.header.stamp = ts; m.name = DOF_NAMES[side]; m.position = [float(v) for v in q]; P['js_' + side].publish(m)
    if preview and frames:
        sc = a.preview_width / W; pw, ph = a.preview_width, int(round(H * sc))
        for n, f in frames.items():
            buf = io.BytesIO(); PI.fromarray(f['rgb']).resize((pw, ph), PI.BILINEAR).save(buf, 'JPEG', quality=80)
            m = CompressedImage(); m.header.stamp = ts; m.header.frame_id = f'{n}_color_optical_frame'; m.format = 'jpeg'; m.data = buf.getvalue()
            P['im_' + n].publish(m)
            k = K['color']; ci = CameraInfo(); ci.header = m.header; ci.width, ci.height = pw, ph; ci.distortion_model = 'plumb_bob'; ci.d = [0.] * 5
            fx, fy, cx, cy = k['fx'] * sc, k['fy'] * sc, k['cx'] * sc, k['cy'] * sc
            ci.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]; ci.r = [1., 0, 0, 0, 1., 0, 0, 0, 1.]; ci.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]
            P['ci_' + n].publish(ci)
            pts = cloud_buffer(f['aligned_mm'], f['rgb'], K['color'], st['cams'][n]['color'], a.cloud_stride)
            cloud = PointCloud2(); cloud.header.stamp = ts; cloud.header.frame_id = 'world'
            cloud.height = 1; cloud.width = len(pts); cloud.is_bigendian = False; cloud.is_dense = True
            cloud.fields = [PointField(name=name, offset=4*j, datatype=PointField.FLOAT32 if j < 3 else PointField.UINT32, count=1) for j, name in enumerate(('x','y','z','rgb'))]
            cloud.point_step = 16; cloud.row_step = 16*len(pts); cloud.data = pts.tobytes()
            P['pc_' + n].publish(cloud)


def publish_status():
    if ros is not None: P['status'].publish(String(data=json.dumps(STATUS)))
    (ROOT / 'bridge' / 'local').mkdir(parents=True, exist_ok=True); (ROOT / 'bridge' / 'local' / 'sim_status.json').write_text(json.dumps(STATUS, indent=1))

# ---------------- recorder ----------------
class Recorder:
    def __init__(self, label):
        stamp_ = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.name = f'ep_{stamp_}_{a.mode}' + (f'_{label}' if label else '')
        self.dir = Path(a.episodes_dir) / self.name; (self.dir / 'frames').mkdir(parents=True, exist_ok=False)
        self.rows = open(self.dir / 'steps.jsonl', 'w'); self.q = queue.Queue(maxsize=8); self.n = 0; self.err = None
        self.t = threading.Thread(target=self._writer, daemon=True); self.t.start()
        meta = {'episode': self.name, 'created': datetime.now().isoformat(), 'mode': a.mode, 'prompt': a.prompt if a.mode == 'policy' else None,
                'git': git_rev(), 'host': os.environ.get('COMPUTERNAME', ''), 'control_hz': a.control_hz, 'update_dt': DT,
                'updates_per_control': UPDATES_PER_CONTROL, 'render_lag_updates': a.render_lag, 'align_backend': alignment.BACKEND,
                'image_size': [H, W], 'intrinsics': K, 'd435i_profile': PROFILE, 'setup': scene.SETUP, 'dof_names': DOF_NAMES,
                'frame_format': 'frames/NNNNNN.npz: <cam>_rgb uint8 HxWx3, <cam>_depth_mm uint16 (depth optical frame), <cam>_aligned_mm uint16 (colour frame)',
                'pose_convention': 'T_world_<frame> 4x4, optical frames (+Z forward, +Y down), state at render time of the stored images'}
        (self.dir / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
    def _writer(self):
        while True:
            item = self.q.get()
            if item is None: return
            try:
                idx, arrays = item; np.savez_compressed(self.dir / 'frames' / f'{idx:06d}.npz', **arrays)
            except Exception as e:
                self.err = repr(e)
    def add(self, st, frames, action, extra):
        arrays = {}
        for n, f in frames.items():
            arrays[f'{n}_rgb'] = f['rgb']; arrays[f'{n}_depth_mm'] = f['depth_mm']; arrays[f'{n}_aligned_mm'] = f['aligned_mm']
        self.q.put((self.n, arrays))
        row = {'i': self.n, 'sim_time': st['sim_time'], 'wall_time': time.time(),
               'T_world_cam': {n: {k: v.tolist() for k, v in d.items()} for n, d in st['cams'].items()},
               'T_world_gripper_base': {s: v.tolist() for s, v in st['gripper_base'].items()},
               'q': {s: v.tolist() for s, v in st['q'].items()}, 'action': action, **extra}
        self.rows.write(json.dumps(row) + '\n'); self.n += 1
    def close(self, outcome):
        self.q.put(None); self.t.join(); self.rows.close()
        files = sorted(p for p in self.dir.rglob('*') if p.is_file() and p.name != 'manifest.json')
        man = {'episode': self.name, 'frames': self.n, 'writer_error': self.err, 'outcome': outcome,
               'files': {str(p.relative_to(self.dir)).replace('\\', '/'): {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
        man['total_bytes'] = sum(v['bytes'] for v in man['files'].values())
        (self.dir / 'manifest.json').write_text(json.dumps(man, indent=1))
        return man

# ---------------- policy client ----------------
policy = None
if a.mode == 'policy':
    from openpi_client import websocket_client_policy
    log('connecting to policy server', a.policy_host, a.policy_port)
    policy = websocket_client_policy.WebsocketClientPolicy(a.policy_host, a.policy_port)
    STATUS['policy_metadata'] = str(policy.get_server_metadata())[:300]

def resize_no_pad(img, h, w):
    return np.asarray(PI.fromarray(img).resize((w, h), PI.BILINEAR))

def cam_to_gripper(st, side, cam):
    T = np.linalg.inv(st['gripper_base'][side]) @ st['cams'][cam]['color']
    return np.r_[T[:3, 3], rot_to_euler_xyz(T[:3, :3])]

# ---------------- main loop ----------------
keep = True
signal.signal(signal.SIGTERM, lambda *_: globals().update(keep=False))
from concurrent.futures import ThreadPoolExecutor
from collections import deque
POOL = ThreadPoolExecutor(max_workers=max(1, a.camera_workers))
def fetch_frames():
    raw = {n: r.fetch() for n, r in rigs.items()}
    return None if any(v is None for v in raw.values()) else raw

def run_episode(ep_idx):
    global keep
    rec = Recorder(a.label) if a.record else None
    if rec: STATUS['recording'] = rec.name
    chunk, k_in_chunk = None, 0; t_start = tl.get_current_time(); step = 0; last_preview = -1e9; lat = []; tcheck = []
    q_from = {s: c.q()[c.arm_idx].copy() for s, c in ctl.items()}; q_to = {s: v.copy() for s, v in q_from.items()}
    g_from = {s: c.grip_cmd for s, c in ctl.items()}; g_to = dict(g_from)
    pending = deque()

    def finish(item, block):
        """Hand a processed frame set to recorder / previews / checks, in order."""
        st, futs, action, extra, preview, stp = item
        if not block and not all(f.done() for f in futs.values()): return False
        frames = {n: f.result() for n, f in futs.items()}
        if stp % 15 == 0:
            chk = {}
            for n, f in frames.items():
                z = f['depth_mm'][H // 2, W // 2] * 1e-3
                if z > 0:
                    pr = st['cams'][n]['depth'] @ np.array([0, 0, z, 1.0])
                    chk[n] = {'render_pose_xyz': [round(float(v), 4) for v in pr[:3]]}
            STATUS['centre_pixel_check'] = chk
            STATUS['valid_depth'] = {n: round(float((f['depth_mm'] > 0).mean()), 3) for n, f in frames.items()}
        publish_state(st, frames, preview)
        if rec: rec.add(st, frames, action, extra)
        return True

    while keep and app.is_running():
        # 1. advance physics, moving every joint target smoothly toward this control step's goal (every physics update)
        N = UPDATES_PER_CONTROL
        for k in range(1, N + 1):
            w = 1.0 if a.no_interp else k / N
            for s_, c in ctl.items(): c.apply(q_from[s_] + (q_to[s_] - q_from[s_]) * w, g_from[s_] + (g_to[s_] - g_from[s_]) * w)
            update()
        q_from = {s_: v.copy() for s_, v in q_to.items()}; g_from = dict(g_to)
        # 2. grab the rendered frames (fast); depth processing goes to worker threads
        raw = fetch_frames()
        if raw is None: continue
        st = rendered_state(); t = st['sim_time'] - t_start
        while not COMMANDS.empty():
            try:
                c = json.loads(COMMANDS.get_nowait()); STATUS['last_command'] = c
                if c.get('cmd') == 'stop': keep = False
                if c.get('cmd') == 'grip': STATUS.setdefault('grip_override', {})[c['arm']] = C.GRIPPER_CLOSED * float(c['value'])
                if c.get('cmd') == 'move': STATUS.setdefault('targets', {})[c['arm']] = list(map(float, c['pos']))
            except Exception as e: STATUS['command_error'] = repr(e)
        # 3. next control goal
        action, extra = None, {}
        if a.mode == 'demo':
            top = scene.SETUP['table']['top_height']
            tg = {'left': np.array([-0.16 + 0.07 * math.sin(0.35 * t), -0.02 + 0.08 * math.cos(0.35 * t), top + 0.16 + 0.05 * math.sin(0.7 * t)]),
                  'right': np.array([0.16 - 0.07 * math.sin(0.35 * t + 1.0), -0.02 + 0.08 * math.cos(0.35 * t + 1.0), top + 0.16 + 0.05 * math.sin(0.7 * t + 1.0)])}
            for s_, p in STATUS.get('targets', {}).items(): tg[s_] = np.array(p)
            phase = (t % 12.0); ramp = min(max((phase - 6.0), 0.0), 1.0) if phase < 11.0 else max(0.0, 12.0 - phase)
            cmd = {}
            for s_ in ctl:
                q_to[s_] = ctl[s_].solve(tg[s_], C.down_quat(0.0))
                g_to[s_] = STATUS.get('grip_override', {}).get(s_, C.GRIPPER_CLOSED * ramp)
                cmd[s_] = {'arm_q_target': q_to[s_].tolist(), 'gripper_drive': g_to[s_], 'tcp_target': tg[s_].tolist()}
            action = {'type': 'dls_cartesian', 'interpolated_over_updates': 1 if a.no_interp else N, **cmd}
        elif a.mode == 'policy':
            side = a.arm
            if chunk is None or k_in_chunk >= a.open_loop:
                q = st['q'][side]; arm_q = q[ctl[side].arm_idx]; g = float(np.clip(q[ctl[side].grip_idx[0]] / C.GRIPPER_CLOSED, 0, 1))
                kc = K['color']; s_ = 180.0 / H
                req = {'observation/exterior_image_1_left': resize_no_pad(raw[a.exterior]['rgb'], 180, 320),
                       'observation/wrist_image': resize_no_pad(raw[f'{side}_wrist']['rgb'], 180, 320),
                       'observation/joint_position': arm_q.astype(np.float64), 'observation/gripper_position': np.array([g], np.float64),
                       'observation/camera_intrinsic': np.array([kc['fx'] * s_, kc['fy'] * s_, kc['cx'] * s_, kc['cy'] * s_], np.float64),
                       'observation/wrist_extrinsic_cam_to_gripper': cam_to_gripper(st, side, f'{side}_wrist').astype(np.float64),
                       'prompt': a.prompt}
                t0 = time.time(); resp = policy.infer(req); lat.append(time.time() - t0)
                chunk = np.asarray(resp['actions']); k_in_chunk = 0
                STATUS['last_inference_s'] = round(lat[-1], 3); STATUS['chunk_shape'] = list(chunk.shape)
                extra['inference_s'] = lat[-1]; extra['cam_to_gripper_sent'] = req['observation/wrist_extrinsic_cam_to_gripper'].tolist()
            act = chunk[k_in_chunk]; k_in_chunk += 1
            q_to[side] = np.clip(act[:7], ctl[side].lo, ctl[side].hi); g_to[side] = C.GRIPPER_CLOSED * float(np.clip(act[7], 0, 1))
            action = {'type': 'cloak_joint_position', 'arm': side, 'raw': act.tolist(), 'arm_q_target': q_to[side].tolist(), 'gripper_drive': g_to[side],
                      'chunk_index': k_in_chunk - 1, 'interpolated_over_updates': 1 if a.no_interp else N}
        # 4. depth processing off the render thread (or inline with --blocking-camera)
        preview = (st['sim_time'] - last_preview) >= 1.0 / max(a.preview_hz, 1e-3)
        if preview: last_preview = st['sim_time']
        futs = {n: POOL.submit(rigs[n].process, raw[n]) for n in rigs}
        pending.append((st, futs, action, extra, preview, step))
        if a.blocking_camera:
            while pending: finish(pending.popleft(), True)
        else:
            while pending and finish(pending[0], False): pending.popleft()
            while len(pending) > 6: finish(pending.popleft(), True)
        if ros is not None: rclpy.spin_once(ros, timeout_sec=0.0)
        step += 1; tcheck.append(time.time())
        if step % 15 == 0:
            tcheck = tcheck[-46:]
            STATUS.update({'episode': ep_idx, 'step': step, 'sim_time': round(st['sim_time'], 3), 'wall_steps_per_s': round((len(tcheck) - 1) / max(tcheck[-1] - tcheck[0], 1e-6), 2),
                           'frame_timing': frame_timing(), 'camera_backlog': len(pending), 'blocking_camera': a.blocking_camera, 'interp': not a.no_interp,
                           'updated': time.time(), 'inference_s_median': round(float(np.median(lat)), 3) if lat else None})
            publish_status(); log('STATUS ' + json.dumps(STATUS))
        if a.seconds and t >= a.seconds: break
    while pending: finish(pending.popleft(), True)
    STATUS['frame_timing_episode'] = frame_timing()
    out = None
    if rec:
        out = rec.close('completed' if keep else 'stopped'); STATUS['last_episode'] = {'name': rec.name, 'frames': out['frames'], 'bytes': out['total_bytes'], 'dir': str(rec.dir)}
        STATUS.pop('recording', None); log('EPISODE ' + json.dumps(STATUS['last_episode']))
    if policy is not None:
        try: policy.signal_episode_done()
        except Exception: pass
    return out

try:
    log('XARM_SIM_READY ' + json.dumps(STATUS))
    for e in range(max(1, a.episodes)):
        if not keep: break
        run_episode(e)
    STATUS['finished'] = True; publish_status(); log('XARM_SIM_DONE ' + json.dumps(STATUS))
except BaseException:
    STATUS['error'] = traceback.format_exc()[-1500:]; publish_status(); log('XARM_SIM_ERROR ' + STATUS['error'])
finally:
    try:
        if ros is not None: ros.destroy_node(); rclpy.shutdown()
    except Exception: pass
    os._exit(0)   # Kit shutdown can hang for minutes on Windows; recordings are already flushed
