"""Optional experimental VLA inference gateway (runs in a SEPARATE GPU env).

Not required for the deterministic mock test. Both backends use the published
checkpoint APIs but have not been exercised against the user's 6.2 simulator.
No output can be commanded without an explicit, validated action mapping.
"""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["pi05", "groot", "unifolm"], required=True)
p.add_argument("--model", required=True)
p.add_argument("--input-map", required=True, help="Path to reviewed model IO config")
p.add_argument("--port", type=int, default=8770)
p.add_argument("--groot-modality-config", default=None)
p.add_argument("--unifolm-url", default="http://127.0.0.1:8777/act")
args = p.parse_args()
config = json.loads(Path(args.input_map).read_text())
if not config.get("approved", False):
    raise SystemExit("Refusing inference gateway: approved=false. Validate all camera, state and joint mappings first.")

import numpy as np
from PIL import Image

if args.kind == "pi05":
    import torch
    from lerobot.policies.pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = PI05Policy.from_pretrained(args.model).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, args.model, preprocessor_overrides={"device_processor": {"device": device}})
elif args.kind == "groot":
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    if not args.groot_modality_config:
        raise SystemExit("GR00T requires --groot-modality-config matching this checkpoint")
    policy = Gr00tN1d7Pipeline.from_pretrained(args.model, modality_config_path=args.groot_modality_config)


def unpack_image(obs, sim_key):
    payload = obs.get("images_png_base64", {}).get(sim_key)
    if not payload:
        raise ValueError(f"Missing camera '{sim_key}' in Isaac observation. Mount and initialize the correct camera.")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB"))


def gather_named_state(obs, names):
    joint_names = obs["joint_names"]
    positions = obs["joint_positions"]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate names in state mapping")
    missing = [n for n in names if n not in joint_names]
    if missing:
        raise ValueError(f"State joint names not found in simulated robot: {missing}")
    return np.asarray([positions[joint_names.index(n)] for n in names], dtype=np.float32)


def infer(raw):
    obs = raw["observation"]
    task = raw["instruction"]
    if args.kind == "pi05":
        expected_images = config["camera_key_map"]
        sample = {"task": task, "observation.state":
                  torch.tensor(gather_named_state(obs, config["state_joint_names"]), dtype=torch.float32)}
        for model_key, sim_key in expected_images.items():
            rgb = unpack_image(obs, sim_key)
            sample[model_key] = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
        sample = preprocess(sample)
        with torch.inference_mode():
            raw_pred = policy.select_action(sample)
            action = postprocess(raw_pred).detach().cpu().numpy().reshape(-1).tolist()
        if len(action) != 8:
            raise ValueError(f"Expected 8D xArm action, got {len(action)}")
        expected_joint_names = config["action_joint_names"]
        if len(expected_joint_names) != 7 or config.get("action_representation") != "absolute_joint_rad":
            raise ValueError("xArm action representation/joints not explicitly validated")
        targets = dict(zip(expected_joint_names, action[:7]))
        # A gripper-specific transfer function must be measured for this asset.
        gripper = config.get("gripper")
        if not gripper or not gripper.get("approved", False):
            raise ValueError("xArm parallel gripper action calibration not approved")
        targets[gripper["joint_name"]] = float(action[7]) * gripper["scale"] + gripper["offset"]
        return {"joint_targets": targets, "raw_action": action, "model": args.model}
    if args.kind == "unifolm":
        from unifolm_backend import predict_unifolm
        return predict_unifolm(obs, task, config, args.unifolm_url, unpack_image, gather_named_state)
    image = unpack_image(obs, config["camera_key_map"]["observation.images.head_stereo_left"])
    arms = gather_named_state(obs, config["arm_state_joint_names"])
    fingers = gather_named_state(obs, config["hand_state_joint_names"])
    if arms.shape != (14,) or fingers.shape != (12,):
        raise ValueError("Expected 14D arm and 12D BrainCo hand state")
    output = policy.get_action(observation={
        "observation.images.head_stereo_left": image,
        "observation.state.arm_q": arms,
        "observation.state.hand_state": fingers,
    }, language_instruction=task)
    delta_arm = np.asarray(output["action.arm_q"])[0].reshape(-1)
    fingers_action = np.asarray(output["action.hand_cmd"])[0].reshape(-1)
    if delta_arm.shape != (14,) or fingers_action.shape != (12,):
        raise ValueError("GR00T returned incorrect action dimensions")
    if config.get("arm_representation") != "relative_joint_rad":
        raise ValueError("GR00T arm representation must be approved as relative")
    if len(config["arm_action_joint_names"]) != 14:
        raise ValueError("Incorrect G1 arm joint map")
    targets = dict(zip(config["arm_action_joint_names"], (arms+delta_arm).tolist()))
    calibration = config.get("hand_action_calibration", [])
    if len(calibration) != 12 or not all(x.get("approved") for x in calibration):
        raise ValueError("Missing approved Revo2 actuator-to-USD retargeting calibration")
    for action, spec in zip(fingers_action, calibration):
        if not 0 <= action <= 1:
            raise ValueError("BrainCo action outside published 0..1 range")
        targets[spec["joint_name"]] = float(action) * spec["scale_rad"] + spec["offset_rad"]
    return {"joint_targets": targets, "raw_arm_delta": delta_arm.tolist(),
            "raw_hand_command": fingers_action.tolist(), "model": args.model, "backend": "groot_n17"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        response = {"healthy": True, "kind": args.kind,
                    "model": args.model, "mapping_approved": config.get("approved", False)}
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            if self.path != "/predict":
                raise ValueError("Unknown endpoint")
            n = int(self.headers.get("Content-Length", 0))
            if n > 20_000_000:
                raise ValueError("Request too large")
            data = json.loads(self.rfile.read(n))
            response = infer(data)
            code = 200
        except Exception as exc:
            response = {"error": str(exc), "joint_targets": {}}
            code = 400
        result = json.dumps(response).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def log_message(self, fmt, *args):
        pass


print(f"VLA {args.kind} gateway on localhost:{args.port} using {args.model}")
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
