"""Statistics for the data fix (tools/eval/act_delta.py, 2026-11-25): per-joint canonical window centres (cut in the largest
gap of the training values) and observation.state statistics of the canonical states, on the training episodes only.
Usage: python make_fix_stats.py --root <lerobot dataset root> --split <split json> --out <json>
The split json holds "per_skill_episodes" {skill: [episodes]} (or "train_episodes": [...])."""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval")))
import act_delta as AD

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sp = json.load(open(a.split, encoding="utf-8"))
eps = sorted({int(e) for v in sp["per_skill_episodes"].values() for e in v}) if "per_skill_episodes" in sp else sorted(int(e) for e in sp["train_episodes"])
df = pd.concat([pd.read_parquet(f, columns=["episode_index", "observation.state"]) for f in sorted(glob.glob(os.path.join(a.root, "data", "*", "*.parquet")))])
S = np.stack(df[df.episode_index.isin(eps)]["observation.state"].values).astype(np.float64)
cen, gap = AD.gap_centers(S)
C = AD.canon_state(S, cen)
st = {"count": [int(len(C))], "min": C.min(0).tolist(), "max": C.max(0).tolist(), "mean": C.mean(0).tolist(), "std": C.std(0).tolist()}
for q, n in ((0.01, "q01"), (0.10, "q10"), (0.50, "q50"), (0.90, "q90"), (0.99, "q99")):
    st[n] = np.quantile(C, q, axis=0).tolist()
# idle arm per skill (left arm acts in S1-S3, right arm in S4: crossbot/datagen task definitions)
tasks = sorted({t for t in pd.read_parquet(os.path.join(a.root, "meta", "tasks.parquet")).index})
RIGHT, LEFT = list(range(8, 16)), list(range(0, 8))
idle = {}
for t in tasks:
    dims = LEFT if "tray" in t else RIGHT
    idle[t] = {"dims": dims, "value": np.median(C[:, dims], axis=0).round(6).tolist(), "acting_arm": "right" if "tray" in t else "left"}
changed = {int(d): int((np.abs(C[:, d] - S[:, d]) > 1e-9).sum()) for d in cen}
out = {"doc": "data fix statistics (act_delta.py canon_state); training episodes only", "episodes": eps, "frames": int(len(S)),
       "centers": {str(k): v for k, v in cen.items()}, "largest_gap_rad": {str(k): round(v, 3) for k, v in gap.items()},
       "frames_changed_by_canon": {str(k): v for k, v in changed.items()}, "state_stats": st, "idle_mask": idle,
       "raw_range": {"min": S.min(0).round(3).tolist(), "max": S.max(0).round(3).tolist()}, "canon_range": {"min": C.min(0).round(3).tolist(), "max": C.max(0).round(3).tolist()},
       "split_file": os.path.basename(a.split), "split_sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest()}
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
print(json.dumps({k: out[k] for k in ("frames", "largest_gap_rad", "frames_changed_by_canon")}))
