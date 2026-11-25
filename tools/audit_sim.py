"""Read-only configuration checker; never sends joint commands."""
import argparse
import json
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim-url", default="http://127.0.0.1:8765")
    p.add_argument("--joint-map", default="configs/sim_joint_map.json")
    args = p.parse_args()
    with urllib.request.urlopen(args.sim_url.rstrip('/')+"/status", timeout=20) as r:
        status = json.load(r)
    cfg = json.loads(Path(args.joint_map).read_text())
    for name in ("xarm_left", "xarm_right", "g1_revo2", "go2"):
        joint_names = status.get(name, {}).get("joints", [])
        approved = cfg.get(name, {}).get("allowed_joint_names", [])
        missing = [x for x in approved if x not in joint_names]
        print(f"{name}: articulation DOFs={len(joint_names)}, allowed={len(approved)}, invalid_mapping={missing}")
    for warning in status.get("warnings", []):
        print("WARNING:", warning)
    print("Cameras:", status.get("camera_keys", []))


if __name__ == "__main__":
    main()
