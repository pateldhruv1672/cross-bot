"""Bounded runtime probe (visible window): ROS 2 rclpy inside Isaac, scene build, camera timing metadata, frame rate.
Usage: isaac launcher -> tools/probe_runtime.py --seconds 40"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--seconds', type=float, default=40); a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'width': 1280, 'height': 720, 'renderer': 'RaytracedLighting'})
R = {'platform': sys.platform, 'env': {k: os.environ.get(k) for k in ['ROS_DISTRO', 'RMW_IMPLEMENTATION', 'ROS_DOMAIN_ID', 'FASTDDS_DEFAULT_PROFILES_FILE']}}
try:
    import numpy as np, omni.usd, omni.timeline
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension('isaacsim.ros2.bridge'); app.update()
    try:
        import rclpy; from std_msgs.msg import String
        rclpy.init(); node = rclpy.create_node('xarm_probe'); pub = node.create_publisher(String, '/xarm_probe', 10)
        pub.publish(String(data='hello')); R['rclpy'] = 'ok ' + str(Path(rclpy.__file__).parent)
    except Exception as e:
        R['rclpy'] = 'FAILED: ' + repr(e)[:400]
    ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
    import scene, alignment
    from d435i_rig import D435iRig
    R['align_backend'] = alignment.BACKEND
    stage = omni.usd.get_context().get_stage(); arms = scene.build(stage); scene.add_wrist_hardware(stage)
    poses = scene.camera_poses()
    rigs = {n: D435iRig(stage, f'{p}/d435i_{n}', pos, q, fps=15, seed=100 + i) for i, (n, (p, pos, q)) in enumerate(poses.items())}
    tl = omni.timeline.get_timeline_interface(); tl.play()
    t0 = time.time(); n = 0; frames = 0; info_sample = None; tread = []
    while time.time() - t0 < a.seconds and app.is_running():
        app.update(); n += 1
        if n % 5 == 0:
            ts = time.time(); f = {k: r.read() for k, r in rigs.items()}
            if all(v is not None for v in f.values()):
                frames += 1; tread.append(time.time() - ts)
                if info_sample is None:
                    s = rigs['left_wrist'].sensors['color']; _, info = s.get_data('rgb')
                    info_sample = {k: (str(v)[:120]) for k, v in (info or {}).items()} if isinstance(info, dict) else str(info)[:400]
                    R['valid_depth'] = {k: round(float((v['depth_mm'] > 0).mean()), 3) for k, v in f.items()}
    el = time.time() - t0
    R.update({'updates': n, 'updates_per_s': round(n / el, 2), 'frame_sets': frames, 'read_ms_median': round(1000 * float(np.median(tread)), 1) if tread else None,
              'camera_info_keys': info_sample, 'sim_time': round(tl.get_current_time(), 2)})
    import subprocess
    try: R['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e: R['gpu'] = repr(e)
except Exception:
    R['error'] = traceback.format_exc()[-2000:]
print('PROBE_RESULT ' + json.dumps(R), flush=True)
os._exit(0)   # Kit shutdown can hang for many minutes on Windows; nothing to save here
