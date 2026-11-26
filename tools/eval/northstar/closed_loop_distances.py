"""Per-run closed-loop distance metrics for training-scene checks on the Windows laptop: closest gripper-to-cup distance,
cup displacement, final/min cup distance to the goal (= where the scripted demonstration of the same scene left the cup at
the end of that skill), cup tilt, one-cup button travel. Output: report_rm/closed_loop_distances.json."""

import json, glob, os, numpy as np
R = r"C:/Users/Dhruv/robotics/northstar-laptop-runs"; DEMO = r"C:/Users/Dhruv/robotics/cup-demo-runs/serve100"
def rows(f): return [json.loads(l) for l in open(f, encoding="utf-8")]
demo_cache = {}
def demo(idx):
    if idx in demo_cache: return demo_cache[idx]
    fs = glob.glob(DEMO + f"/a*_i{idx:05d}/batch_000/*/steps.jsonl")
    demo_cache[idx] = rows(fs[0]) if fs else None; return demo_cache[idx]
out = []
runs = [(d, int(os.path.basename(d).split("_s")[-1][0])) for d in glob.glob(R + "/tsc_*")] + \
       [(d, int(os.path.basename(d)[1])) for d in glob.glob(R + "/pi05_003000/s*_*") if os.path.isdir(d) and __import__("re").fullmatch(r"s\d_\d+", os.path.basename(d))]
for d, k in runs:
    name = os.path.relpath(d, R).replace("\\", "/")
    if "replay" in name: k = 1
    for f in glob.glob(d + "/batch_000/*/steps.jsonl"):
        idx = int(os.path.basename(os.path.dirname(f)).split("__")[3])
        r = rows(f); p = [x for x in r if str(x.get("phase", "")).startswith(("policy", "replay"))] or [x for x in r if x.get("stage") == f"S{k}"]
        if not p: out.append({"run": name, "scene": idx, "skill": k, "note": "no policy rows"}); continue
        dm = demo(idx); goal = None; demo_grasp = None
        if dm:
            ds = [x for x in dm if x.get("stage") == {1: "to_spout", 2: "press", 3: "to_handover", 4: "to_tray"}[k]]
            if ds:
                goal = np.array(ds[-1]["object_pose"]["pos"])
                cl_ = [x for x in ds if x.get("phase") == "close"]
                if cl_: demo_grasp = min(np.linalg.norm(np.array(cl_[0]["arms"][a]["tcp_pos"]) - np.array(cl_[0]["object_pose"]["pos"])) for a in ("left", "right"))
        cup = np.array([x["object_pose"]["pos"] for x in p])
        tcp = {a: np.array([x["arms"][a]["tcp_pos"] for x in p]) for a in ("left", "right")}
        dmin = min(float(np.linalg.norm(tcp[a] - cup, axis=1).min()) for a in ("left", "right"))
        q = p[-1]["object_pose"]["quat"]; w, x_, y, z = q; tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (x_ * x_ + y * y), -1, 1))))
        btn = max(float((x.get("buttons") or {}).get("one_cup", 0)) for x in p)
        out.append({"run": name, "scene": idx, "skill": k, "policy_steps": len(p), "tcp_cup_min_m": round(dmin, 3), "demo_grasp_tcp_cup_m": None if demo_grasp is None else round(float(demo_grasp), 3),
                    "cup_moved_m": round(float(np.linalg.norm(cup[-1] - cup[0])), 3), "cup_goal_xy_end_m": None if goal is None else round(float(np.linalg.norm(cup[-1][:2] - goal[:2])), 3),
                    "cup_goal_xy_min_m": None if goal is None else round(float(np.linalg.norm(cup[:, :2] - goal[:2], axis=1).min()), 3), "cup_tilt_end_deg": round(tilt, 1), "one_cup_travel_max_mm": round(1000 * btn, 2),
                    "brewing": any((x.get("machine") or {}).get("brewing") == "one_cup" for x in p)})
json.dump(out, open(r"C:/Users/Dhruv/robotics/report_rm/closed_loop_distances.json", "w"), indent=1)
print(len(out))

