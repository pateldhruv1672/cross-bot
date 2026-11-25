"""Bootstrap semantic/spatial memory from explicitly labeled Isaac ground truth.

This is a SEEDING utility, not a visual object detector. Label any experiments
using these facts as privileged sim-ground-truth memory conditions.
"""
import argparse
import json
import urllib.request
import uuid
from cogport.memory import MemoryStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-url", default="http://127.0.0.1:8765")
    parser.add_argument("--robot", choices=["xarm_left", "xarm_right", "g1_revo2", "go2"], default="xarm_left")
    parser.add_argument("--db", default="data/memory.sqlite")
    parser.add_argument("--snapshot", default="data/scene_snapshot.json")
    args = parser.parse_args()
    with urllib.request.urlopen(f"{args.sim_url}/observe?robot={args.robot}", timeout=10) as r:
        obs = json.load(r)
    m = MemoryStore(args.db)
    for name, data in obs["objects"].items():
        m.put_entity(name, name.replace("_", " "), frame=data["frame"], xyz=data["xyz"],
                     attributes={"provenance": "isaac_sim_ground_truth"},
                     origin=args.robot, confidence=1.0)
        m.add_visual_observation(uuid.uuid4().hex, name, args.robot, "isaac_gt", data["frame"],
                                 data["xyz"], caption=f"Simulator ground truth for {name}")
    print("Saved memory snapshot:", args.snapshot, "sha256:", m.save_snapshot(args.snapshot))
    m.close()


if __name__ == "__main__":
    main()
