"""Delta-state action statistics for train_act_delta.py, from the training episodes only (no model, CPU).
Usage: python make_delta_stats.py --root <dataset root> --split25 <split_train25.json> --job act_s1 --chunk 100 --out <json>"""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, "..", "..", "eval"))]
import act_delta as AD

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--split25", required=True)
ap.add_argument("--job", default="act_s1"); ap.add_argument("--chunk", type=int, default=100); ap.add_argument("--out", required=True)
ap.add_argument("--std-floor", type=float, default=1e-3, help="minimum std (rad / gripper units): idle-arm dims are ~constant and "
                "would otherwise be divided by ~0 in MEAN_STD normalization (cf. the constant-dim guard in tools/wam/action_space.py)")
a = ap.parse_args()
raw = open(a.split25, "rb").read(); s = json.loads(raw)
if a.job == "all":     # every episode of the dataset (Dhruv 2026-11-24: SmolVLA on all 400 episodes, all 4 skills)
    import glob as _g, pyarrow.parquet as _pq
    task = "all"; eps = sorted({int(e) for f in _g.glob(os.path.join(a.root, "data/*/*.parquet")) for e in _pq.read_table(f, columns=["episode_index"]).column(0).to_pylist()})
else:
    task, v = next((t, v) for t, v in s["per_task"].items() if v["job"] == a.job)
    eps = sorted(v["train"])
st = AD.compute_delta_stats(a.root, eps, chunk=a.chunk)
raw_std = st["std"].copy(); st["std"] = st["std"].clip(min=a.std_floor).astype(st["std"].dtype)
out = {"doc": "delta-state action statistics (tools/eval/act_delta.py), training episodes only", "job": a.job, "task": task,
       "episodes": eps, "chunk": a.chunk, "delta_state_index": AD.DELTA_STATE_INDEX, "split_file": os.path.basename(a.split25),
       "split_sha256": hashlib.sha256(raw).hexdigest(), "std_floor": a.std_floor, "std_unfloored": raw_std.tolist(),
       "action_delta_state": AD.stats_to_json(st)}
out["sha256_of_inputs"] = hashlib.sha256(json.dumps({k: out[k] for k in ("episodes", "chunk", "delta_state_index", "split_sha256", "std_floor")}, sort_keys=True).encode()).hexdigest()
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
print(json.dumps({"out": a.out, "count": int(st["count"][0]), "mean": [round(float(x), 4) for x in st["mean"]], "std": [round(float(x), 4) for x in st["std"]]}))
