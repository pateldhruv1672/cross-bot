#!/usr/bin/env python3
"""Build the training view of the Cross-Bot serve100 dataset on the Spark (derived, rebuildable).
Source: ~/Dhruv/data/crossbot-serve100 (public HF dataset, merged root). Output: ~/Dhruv/data/crossbot-serve100-rgb.
Keeps 3 RGB videos (hard links, byte identical), observation.state (16), action (16) and the LeRobot index columns;
drops depth images and the aux/privileged/label columns so training does not read 70 GB of depth per epoch.
Also writes split.json: 100 runs -> 90 train / 10 validation by run (all 4 skills of a run in the same split),
chosen by sha1 of the run id (deterministic), with episode lists per task."""
import json, os, shutil, hashlib, sys
from pathlib import Path
import pyarrow.parquet as pq, pyarrow as pa

SRC = Path.home() / "Dhruv/data/crossbot-serve100"; DST = Path.home() / "Dhruv/data/crossbot-serve100-rgb"
KEEP_FEAT = ["observation.images.left_wrist", "observation.images.right_wrist", "observation.images.bird_eye", "observation.state", "action",
             "timestamp", "frame_index", "episode_index", "index", "task_index"]
info = json.load(open(SRC / "meta/info.json"))
miss = [k for k in KEEP_FEAT if k not in info["features"]]
if miss: sys.exit("missing features: %s" % miss)
if DST.exists(): shutil.rmtree(DST)
(DST / "meta").mkdir(parents=True)
cols = [k for k in KEEP_FEAT if info["features"][k]["dtype"] != "video"]
nrows = 0
for p in sorted((SRC / "data").rglob("*.parquet")):
    q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True)
    t = pq.read_table(p, columns=cols)
    meta = dict(t.schema.metadata or {})
    if b"huggingface" in meta:   # keep the HF features metadata consistent with the kept columns
        hf = json.loads(meta[b"huggingface"]); f = hf.get("info", {}).get("features")
        if isinstance(f, dict): hf["info"]["features"] = {k: v for k, v in f.items() if k in cols}
        meta[b"huggingface"] = json.dumps(hf).encode()
    t = t.replace_schema_metadata(meta)
    pq.write_table(t, q, compression="zstd", row_group_size=t.num_rows or None); nrows += t.num_rows
for p in sorted((SRC / "videos").rglob("*.mp4")):
    if not any(("/" + v + "/") in str(p) for v in KEEP_FEAT[:3]): continue
    q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True); os.link(p, q)
info2 = dict(info); info2["features"] = {k: v for k, v in info["features"].items() if k in KEEP_FEAT}
json.dump(info2, open(DST / "meta/info.json", "w"), indent=4)
st = json.load(open(SRC / "meta/stats.json")); json.dump({k: v for k, v in st.items() if k in KEEP_FEAT}, open(DST / "meta/stats.json", "w"))
shutil.copyfile(SRC / "meta/tasks.parquet", DST / "meta/tasks.parquet")
for p in sorted((SRC / "meta/episodes").rglob("*.parquet")):
    t = pq.read_table(p); keep = [c for c in t.column_names if not c.startswith("stats/") or c.split("/")[1] in KEEP_FEAT]
    q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True); pq.write_table(t.select(keep), q, compression="zstd")
for f in ("crossbot_episodes.jsonl", "crossbot_cameras.json", "crossbot_export.json"):
    if (SRC / "meta" / f).exists(): shutil.copyfile(SRC / "meta" / f, DST / "meta" / f)
# split by run
prov = [json.loads(l) for l in open(SRC / "meta/crossbot_episodes.jsonl") if l.strip()]
ep = pq.read_table(next((DST / "meta/episodes").rglob("*.parquet")), columns=["episode_index", "tasks"]).to_pylist()
task_of = {int(r["episode_index"]): r["tasks"][0] for r in ep}
def run_id(p): return str(p.get("source_dir") or p.get("shard_root", "") + "#" + str(p.get("seed")))
runs = sorted({run_id(p) for p in prov}, key=lambda r: hashlib.sha1(r.encode()).hexdigest())
val_runs = set(runs[:10])
tasks = sorted(set(task_of.values()), key=lambda t: min(e for e, x in task_of.items() if x == t))
split = {"rule": "by run; validation = first 10 runs by sha1(run id); all skills of a run in the same split", "runs": len(runs),
         "val_runs": sorted(val_runs), "tasks": tasks, "per_task": {}}
for t in tasks:
    tr = sorted(int(p["episode_index"]) for p in prov if task_of[int(p["episode_index"])] == t and run_id(p) not in val_runs)
    va = sorted(int(p["episode_index"]) for p in prov if task_of[int(p["episode_index"])] == t and run_id(p) in val_runs)
    split["per_task"][t] = {"train": tr, "val": va}
split["train_all"] = sorted(e for t in tasks for e in split["per_task"][t]["train"])
split["val_all"] = sorted(e for t in tasks for e in split["per_task"][t]["val"])
json.dump(split, open(DST / "split.json", "w"), indent=1)
print("SLIM " + json.dumps({"rows": nrows, "episodes": len(task_of), "runs": len(runs), "train_eps": len(split["train_all"]), "val_eps": len(split["val_all"]),
      "per_task": {t[:40]: [len(v["train"]), len(v["val"])] for t, v in split["per_task"].items()},
      "has_quantiles": all("q01" in st.get(k, {}) for k in ("observation.state", "action"))}))
