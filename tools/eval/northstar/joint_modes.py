"""Joint-space mode analysis of a LeRobot skill dataset (no model, CPU). For each skill (task), each episode's arm
configuration at the grasp frame (first frame with the acting gripper target > 0.3) and at the last frame is binned
into a mode key: the 2*pi branch of j7 and the sign pattern of (j1, j3, j5) relative to the training start pose.
The xArm-7 is redundant and j7 has a +-2*pi range, so the planner can reach the same tool pose with different joint
vectors; a regression policy (ACT, L1) trained on several modes averages them. Prints per skill the mode counts.
Usage: python joint_modes.py --root <dataset root> [--out modes.json]"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="")
a = ap.parse_args()
df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "task_index"]) for f in glob.glob(os.path.join(a.root, "data/*/*.parquet"))])
split = json.load(open(os.path.join(a.root, "split.json")))


def key(q, arm):
    o = 0 if arm == "left" else 8
    j1, j3, j5, j7 = q[o + 0], q[o + 2], q[o + 4], q[o + 6]
    return f"{arm[0]}:j7{'+' if j7 > 0 else '-'} j1{'+' if j1 > 0 else '-'} j3{'+' if j3 > 0 else '-'} j5{'+' if j5 > 0 else '-'}"


res = {}
for ti, task in enumerate(split["tasks"]):
    arm = "right" if ti == 3 else "left"; gi = 15 if arm == "right" else 7
    out = {"train": {}, "val": {}}
    for grp in ("train", "val"):
        eps = split["per_task"][task][grp]
        for e, g in df[df.episode_index.isin(eps)].groupby("episode_index"):
            A = np.stack(g.sort_values("frame_index")["action"].values)
            i = int(np.argmax(A[:, gi] > 0.3)) if (A[:, gi] > 0.3).any() else len(A) - 1
            k = key(A[i], arm) + " | end " + key(A[-1], arm)
            out[grp].setdefault(k, []).append(int(e))
    res[task] = out
    tr = sorted(out["train"].items(), key=lambda kv: -len(kv[1]))
    print(f"skill {ti + 1} ({arm}): {len(tr)} train modes; top: " + "; ".join(f"{k} x{len(v)}" for k, v in tr[:4]))
    print(f"   val modes: " + "; ".join(f"{k} x{len(v)}" for k, v in sorted(out['val'].items(), key=lambda kv: -len(kv[1]))))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
