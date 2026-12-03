"""Reduce the training dataset (LeRobot v3, crossbot-serve100) to state, action, cup pose, skill and episode per frame.

Usage: python reduce_training.py <dataset_root> <out_dir>   (read-only on the dataset; images are not read)
"""
import pyarrow.parquet as pq, glob, numpy as np, json, sys, os
root = os.path.expanduser(sys.argv[1]); outd = sys.argv[2]; os.makedirs(outd, exist_ok=True)
files = sorted(glob.glob(root + "/data/chunk-*/file-*.parquet"))
cols = ["episode_index", "frame_index", "observation.state", "action", "privileged.object_pose", "skill.id", "task.acting_arm", "aux.phase", "time.sim_s"]
sch = pq.read_schema(files[0]); print({c: str(sch.field(c).type) for c in cols if c in sch.names})
out = {c: [] for c in cols}
for f in files:
    t = pq.read_table(f, columns=[c for c in cols if c in sch.names])
    for c in t.column_names: out[c].extend(t.column(c).to_pylist())
arr = {}
for c, v in out.items():
    if not v: continue
    if isinstance(v[0], (list, tuple)): arr[c] = np.array(v, dtype=np.float32)
    elif isinstance(v[0], str): arr[c] = np.array(v)
    else: arr[c] = np.array(v)
np.savez_compressed(os.path.join(outd, "train_serve100.npz"), **{k.replace(".", "__"): a for k, a in arr.items()})
print({k: (a.shape, a.dtype) for k, a in arr.items()})
eps = [json.loads(l) for l in open(root + "/meta/crossbot_episodes.jsonl")]
keep = [{k: e.get(k) for k in ("episode_index", "episode", "task", "variant", "index", "split", "frames")} | {"excluded": (e.get("labels") or {}).get("excluded_from_training"), "success": (e.get("labels") or {}).get("success")} for e in eps]
json.dump(keep, open(os.path.join(outd, "train_serve100_eps.json"), "w"))
print(len(keep), keep[1])
