"""Real-hardware xArm7 bridge implementing the SAME HTTP contract as
isaacsim/run_scene.py (/status, /observe, /command, /reset).

This is the sim2real seam: cogport/adapters.py's RemoteIsaacRobot is a plain
HTTP/JSON client that only assumes this contract -- it has no Isaac-specific
code. Point --sim-url at this bridge instead of the Isaac Sim one and the
entire LangGraph planner/memory/benchmark stack runs unchanged against a
real robot.

NOT YET RUN AGAINST PHYSICAL HARDWARE. Written from the xArm Python SDK's
documented API and cross-checked against this machine's own prior real-robot
project (xarm-teleop), which validated the same joint1..joint7 + drive_joint
convention and is_radian=True usage on real xArm7 hardware. Connect one real
arm and verify /status reports the expected joint names before trusting this
for anything beyond a dry run.

Unlike the simulated bridge, this one has no ground-truth object poses to
report. /observe's "objects" and "verified" fields are intentionally omitted
here rather than filled with fabricated positions -- a real perception
system (camera + detector) must be wired in and explicitly cited before any
caller can treat "verified" as meaning something. Commanding this without
that perception path means pick_object/place_object skills can execute
motion but can never be SIM_VERIFIED; they will time out as
SKILL_TIMEOUT_UNVERIFIED, which is correct behavior, not a bug.

Safety: every command passes through the exact same configs/sim_joint_map.json
gate (allowed_joint_names + max_delta_rad) as the simulated bridge. A joint
name or delta that would be rejected in sim is rejected here too, by design --
sim2real parity on the safety gate is the entire point, not an afterthought.
"""
import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

parser = argparse.ArgumentParser()
parser.add_argument("--ip", required=True, help="Real xArm7 controller IP address")
parser.add_argument("--robot-name", default="xarm_left", help="Name this arm answers to in /observe, /command")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--joint-map", default="configs/sim_joint_map.json")
args = parser.parse_args()

from xarm.wrapper import XArmAPI  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
conf_path = Path(args.joint_map)
if not conf_path.is_absolute():
    conf_path = ROOT / conf_path
joint_map = json.loads(conf_path.read_text()) if conf_path.exists() else {}

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
GRIPPER_JOINT = "drive_joint"
JOINT_NAMES = ARM_JOINTS + [GRIPPER_JOINT]

arm = XArmAPI(args.ip, is_radian=True)
arm.motion_enable(enable=True)
arm.set_mode(0)
arm.set_state(state=0)
arm.set_gripper_enable(True)
arm.set_gripper_mode(0)

status = {"scene_ready": False, "warnings": [], "hardware": "real_xarm7", "ip": args.ip}


def read_joint_positions():
    code, angles = arm.get_servo_angle(is_radian=True)
    if code != 0:
        raise RuntimeError(f"get_servo_angle failed, code={code}")
    code, gripper_pos = arm.get_gripper_position()
    if code != 0:
        raise RuntimeError(f"get_gripper_position failed, code={code}")
    # Real SDK gripper units are ~0..850 (closed..open); sim's drive_joint is
    # ~0..0.85 rad. This is the one calibration point that needs confirming
    # against the exact asset in use -- see docs/POLICIES.md pi05 gripper note.
    gripper_rad = (gripper_pos or 0.0) / 1000.0
    return list(angles[:7]) + [gripper_rad]


def gather_observation(robot_name):
    if robot_name != args.robot_name:
        raise ValueError("Unknown robot")
    positions = read_joint_positions()
    return {
        "robot": robot_name,
        "joint_names": JOINT_NAMES,
        "joint_positions": positions,
        "images_png_base64": {},
        "verification_method": "no_perception_system_wired_in; motion-only, cannot verify pick/place",
    }


def run_command(payload):
    name, targets = payload.get("robot"), payload.get("targets", {})
    if name != args.robot_name or not isinstance(targets, dict):
        return {"ok": False, "error": "Unknown robot or malformed targets"}
    allowed = joint_map.get(name, {}).get("allowed_joint_names", [])
    if not allowed:
        return {"ok": False, "error": "NO_APPROVED_JOINT_MAP; inspect /status and populate configs/sim_joint_map.json"}
    max_delta = joint_map[name].get("max_delta_rad", 0.06)
    actual = read_joint_positions()
    arm_targets = {}
    gripper_target = None
    for joint, value in targets.items():
        if joint not in allowed or joint not in JOINT_NAMES:
            return {"ok": False, "error": f"Unapproved or nonexistent joint: {joint}"}
        value = float(value)
        idx = JOINT_NAMES.index(joint)
        if not (value == value) or abs(value - actual[idx]) > max_delta:  # NaN-safe finite check
            return {"ok": False, "error": f"Unsafe joint delta: {joint}"}
        if joint == GRIPPER_JOINT:
            gripper_target = value
        else:
            arm_targets[joint] = value
    if not arm_targets and gripper_target is None:
        return {"ok": False, "error": "Empty targets"}
    if arm_targets:
        full = list(read_joint_positions()[:7])
        for joint, value in arm_targets.items():
            full[ARM_JOINTS.index(joint)] = value
        code = arm.set_servo_angle(angle=full, is_radian=True, wait=False)
        if code != 0:
            return {"ok": False, "error": f"set_servo_angle failed, code={code}"}
    if gripper_target is not None:
        code = arm.set_gripper_position(gripper_target * 1000.0, wait=False)
        if code != 0:
            return {"ok": False, "error": f"set_gripper_position failed, code={code}"}
    return {"ok": True, "applied_joint_names": list(targets)}


status["joints"] = {args.robot_name: {"joints": JOINT_NAMES, "dofs": len(JOINT_NAMES)}}
status["scene_ready"] = True
requests = queue.Queue()


def process_request(route, body):
    u = urlparse(route)
    if u.path == "/status":
        return status
    if u.path == "/observe":
        name = parse_qs(u.query).get("robot", [None])[0]
        return gather_observation(name)
    if u.path == "/command":
        return run_command(body)
    if u.path == "/reset":
        arm.set_state(state=0)
        return {"ok": True, "note": "Real arm state reset; no scene/prop reset exists on hardware"}
    return {"error": "Unknown endpoint"}


class Handler(BaseHTTPRequestHandler):
    def _serve(self, post=False):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length)) if post and length else None
            result = process_request(self.path, payload)
            status_code = 200 if "error" not in result else 400
        except Exception as exc:
            result, status_code = {"error": str(exc)}, 500
        data = json.dumps(result).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._serve(False)

    def do_POST(self):
        self._serve(True)

    def log_message(self, fmt, *a):
        pass


server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
print(f"[cogport] Real xArm7 bridge for '{args.robot_name}' at {args.ip}, listening on http://127.0.0.1:{args.port}")
print("[cogport] Joint map:", json.dumps(joint_map.get(args.robot_name, {}), indent=2))
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    arm.disconnect()
