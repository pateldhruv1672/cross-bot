"""Joint-limit and training-range check for recorded S1 episodes (left arm).
Usage: python3 tools/eval/northstar/s1_joint_limits.py <policy dir> [<policy dir> ...]  ->  <policy dir>/joint_limits.json
For each episode: per joint the measured min/max, the first time the joint leaves the training range of the 22 GR00T training
runs (tools/groot/data/train_meta/stats.json observation.state min/max, dims 0-6), and the time spent within 0.02 rad of the
xArm-7 hardware limits (the arm "running into its joint limits")."""
import glob, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ST = json.loads((ROOT / "tools/groot/data/train_meta/stats.json").read_text())["observation.state"]
TMIN, TMAX = np.array(ST["min"][:7]), np.array(ST["max"][:7])
TWO_PI = 2 * np.pi
HW = np.array([[-TWO_PI, TWO_PI], [-2.059, 2.0944], [-TWO_PI, TWO_PI], [-0.19198, 3.927], [-TWO_PI, TWO_PI], [-1.69297, 3.14159], [-TWO_PI, TWO_PI]])
FPS, NEAR = 15.0, 0.02


def episode(ep):
    q = np.array([json.loads(l)["arms"]["left"]["q"] for l in open(os.path.join(ep, "steps.jsonl"))], float)
    out = {"episode": os.path.basename(ep), "frames": len(q), "joints": []}
    for j in range(7):
        x = q[:, j]; outside = (x < TMIN[j] - 1e-3) | (x > TMAX[j] + 1e-3); near = (x < HW[j, 0] + NEAR) | (x > HW[j, 1] - NEAR)
        out["joints"].append({"j": j + 1, "min": round(float(x.min()), 3), "max": round(float(x.max()), 3),
                              "train": [round(float(TMIN[j]), 3), round(float(TMAX[j]), 3)],
                              "first_outside_train_s": round(float(np.argmax(outside)) / FPS, 2) if outside.any() else None,
                              "s_at_hw_limit": round(float(near.sum()) / FPS, 2)})
    out["left_train_range"] = any(j["first_outside_train_s"] is not None for j in out["joints"])
    out["hit_hw_limit"] = any(j["s_at_hw_limit"] > 0 for j in out["joints"])
    out["joints_at_hw_limit"] = [j["j"] for j in out["joints"] if j["s_at_hw_limit"] > 0]
    return out


for d in sys.argv[1:]:
    eps = [episode(e) for e in sorted(glob.glob(os.path.join(d, "b*", "batch_*", "t*__*"))) if os.path.exists(os.path.join(e, "steps.jsonl")) and "_hang" not in e]
    summ = {"episodes": len(eps), "left_train_range": sum(e["left_train_range"] for e in eps), "hit_hw_limit": sum(e["hit_hw_limit"] for e in eps)}
    json.dump({"summary": summ, "episodes": eps}, open(os.path.join(d, "joint_limits.json"), "w"), indent=1)
    print(os.path.basename(d.rstrip("/")), json.dumps(summ))
