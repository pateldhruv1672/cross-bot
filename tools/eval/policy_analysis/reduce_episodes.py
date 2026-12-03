"""Reduce recorded evaluation runs to the per-step fields the policy analysis needs (read-only on the run folders).

Usage: python reduce_episodes.py <run_root> <out.json.gz>
Walks <run_root>/**/steps.jsonl (crossbot-episode/v1, 15 Hz) and every batch summary.json, keeps per step:
[t_sim, stage, phase, acting_arm, tcp_left, tcp_right, grip_left, grip_right, q_left, q_right,
 cup_pos, cup_quat(w,x,y,z), buttons, fill_fraction, action_q_left, action_q_right, action_grip_left, action_grip_right].
"""
import json, gzip, sys, os, glob
root, out = sys.argv[1], sys.argv[2]
def r(v):
    if isinstance(v, float): return round(v, 4)
    if isinstance(v, list): return [r(x) for x in v]
    if isinstance(v, dict): return {k: r(x) for k, x in v.items()}
    return v
res = {}
for sp in glob.glob(os.path.join(root, "**", "steps.jsonl"), recursive=True):
    rel = os.path.relpath(sp, root).replace("\\", "/")
    T = []
    with open(sp, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            d = json.loads(line)
            A = d.get("arms") or {}; L = A.get("left") or {}; R = A.get("right") or {}
            op = d.get("object_pose") or {}
            T.append(r([d.get("t_sim"), d.get("stage"), d.get("phase"), d.get("acting_arm"),
                        L.get("tcp_pos"), R.get("tcp_pos"), L.get("gripper"), R.get("gripper"),
                        L.get("q"), R.get("q"), op.get("pos"), op.get("quat"),
                        d.get("buttons"), (d.get("fill") or {}).get("fraction"), ((d.get("action") or {}).get("left") or {}).get("q"), ((d.get("action") or {}).get("right") or {}).get("q"), ((d.get("action") or {}).get("left") or {}).get("gripper"), ((d.get("action") or {}).get("right") or {}).get("gripper")]))
    res[rel] = T
sums = {}
for s in glob.glob(os.path.join(root, "**", "summary.json"), recursive=True):
    with open(s, encoding="utf-8") as f: sums[os.path.relpath(s, root).replace("\\", "/")] = json.load(f)
jl = {}
for s in glob.glob(os.path.join(root, "**", "joint_limits*.json"), recursive=True):
    with open(s, encoding="utf-8") as f: jl[os.path.relpath(s, root).replace("\\", "/")] = json.load(f)
os.makedirs(os.path.dirname(out), exist_ok=True)
with gzip.open(out, "wt", encoding="utf-8") as g: json.dump({"steps": res, "summaries": sums, "joint_limits": jl}, g)
print("episodes", len(res), "summaries", len(sums), "bytes", os.path.getsize(out))
