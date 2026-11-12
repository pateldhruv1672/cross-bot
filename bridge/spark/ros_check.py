#!/usr/bin/python3
"""Spark-side ROS 2 check against the laptop simulator: measures topic rates/ages over Tailscale, decodes a preview
JPEG, reads /sim/status, and (with --command) sends a /sim/command and waits for the laptop to acknowledge it.
Run after `source bridge/spark/ros_env.sh` with /usr/bin/python3 (ROS Jazzy rclpy; not Miniforge). Prints one JSON object."""
import argparse, io, json, time
import rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, JointState, CameraInfo
from tf2_msgs.msg import TFMessage
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
ap = argparse.ArgumentParser(); ap.add_argument('--seconds', type=float, default=20); ap.add_argument('--command', default='')
a = ap.parse_args()
rclpy.init(); n = rclpy.create_node('spark_ros_check')
stats = {}; last = {}; status = {}
def cb(name):
    def f(m):
        s = stats.setdefault(name, {'count': 0, 'first': time.time(), 'bytes': 0}); s['count'] += 1; s['last'] = time.time()
        if isinstance(m, CompressedImage): s['bytes'] += len(m.data); last[name] = m
        if isinstance(m, JointState): last[name] = m
    return f
rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
subs = [n.create_subscription(Clock, '/clock', cb('/clock'), 10), n.create_subscription(TFMessage, '/tf', cb('/tf'), 10),
        n.create_subscription(JointState, '/left/joint_states', cb('/left/joint_states'), 10),
        n.create_subscription(String, '/sim/status', lambda m: status.update(json.loads(m.data)), rel)]
for cam in ['left_wrist', 'right_wrist', 'bird_eye']:
    subs.append(n.create_subscription(CompressedImage, f'/{cam}/color/image_preview/compressed', cb(f'/{cam}/preview'), qos_profile_sensor_data))
cmd_pub = n.create_publisher(String, '/sim/command', rel)
t0 = time.time(); sent = False
while time.time() - t0 < a.seconds:
    rclpy.spin_once(n, timeout_sec=0.05)
    if a.command and not sent and time.time() - t0 > a.seconds / 2 and cmd_pub.get_subscription_count() > 0:
        cmd_pub.publish(String(data=a.command)); sent = time.time()
out = {'topics': {}, 'status': {k: status.get(k) for k in ['mode', 'step', 'sim_time', 'wall_steps_per_s', 'last_command', 'recording', 'centre_pixel_check', 'git']},
       'command_sent': bool(sent), 'command_acknowledged': bool(sent and status.get('last_command') == json.loads(a.command)) if a.command else None,
       'command_subscribers_seen': cmd_pub.get_subscription_count()}
for k, s in stats.items():
    dur = max(s.get('last', s['first']) - s['first'], 1e-6)
    out['topics'][k] = {'count': s['count'], 'hz': round((s['count'] - 1) / dur, 2) if s['count'] > 1 else 0, 'kB_per_msg': round(s['bytes'] / max(s['count'], 1) / 1024, 1) if s['bytes'] else None}
img = last.get('/bird_eye/preview')
if img is not None:
    from PIL import Image; im = Image.open(io.BytesIO(bytes(img.data))); out['bird_eye_preview_decoded'] = list(im.size)
    im.save('/tmp/bird_eye_preview_from_laptop.jpg')
print(json.dumps(out)); n.destroy_node(); rclpy.shutdown()
