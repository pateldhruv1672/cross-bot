
"""Train-only normalization view of crossbot-serve100-rgb (2026-11-24).
Hardlinks data/ and videos/ unchanged, copies meta/, and replaces observation.state and action stats in meta/stats.json
with stats computed over the 360 TRAIN episodes of split.json only. Image stats are kept from the source release (disclosed).
Writes a NEW root; never touches the source view."""
import os, json, glob, shutil, hashlib, numpy as np, pyarrow.parquet as pq
SRC = os.path.expanduser("~/Dhruv/data/crossbot-serve100-rgb"); DST = SRC + "-train"
assert not os.path.exists(DST), DST + " exists"
split = json.load(open(f"{SRC}/split.json")); train = set(split["train_all"]); assert len(train) == 360
for sub in ("data", "videos"):
    for f in glob.glob(f"{SRC}/{sub}/**/*", recursive=True):
        if os.path.isfile(f):
            g = f.replace(SRC, DST, 1); os.makedirs(os.path.dirname(g), exist_ok=True); os.link(f, g)
shutil.copytree(f"{SRC}/meta", f"{DST}/meta"); shutil.copy(f"{SRC}/split.json", f"{DST}/split.json")
cols = ["episode_index", "observation.state", "action"]
parts = [pq.read_table(f, columns=cols).to_pandas() for f in sorted(glob.glob(f"{SRC}/data/*/*.parquet"))]
import pandas as pd; df = pd.concat(parts); tr = df[df.episode_index.isin(train)]
st = json.load(open(f"{SRC}/meta/stats.json")); old = {k: st[k] for k in ("observation.state", "action")}
for k in ("observation.state", "action"):
    x = np.stack(tr[k].to_numpy()).astype(np.float64)
    st[k] = {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [int(len(x))],
             **{f"q{q:02d}": np.quantile(x, q / 100, axis=0).tolist() for q in (1, 10, 50, 90, 99)}}
json.dump(st, open(f"{DST}/meta/stats.json", "w"), indent=1)
info = {"source": SRC, "train_episodes": len(train), "train_frames": int(len(tr)), "all_frames": int(len(df)),
        "replaced": ["observation.state", "action"], "kept_from_source": "image stats (computed by the export over the whole release)",
        "max_abs_mean_shift": {k: float(np.max(np.abs(np.array(st[k]["mean"]) - np.array(old[k]["mean"])))) for k in old}}
json.dump(info, open(f"{DST}/TRAIN_STATS_VIEW.json", "w"), indent=1); print(json.dumps(info))
