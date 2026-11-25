"""Offline validation of a pi0.5 checkpoint on the 40 held-out episodes (frame cache, no simulation).
For anchors every 13 frames of every validation episode: sample one 30-step chunk with the ground-truth stage as
input (as in training) and report, in ABSOLUTE units after decoding (state added back on arm joints):
  L1 over the first 12 steps (comparable to the LiLa-WAM numbers) and over the 26 executed steps, per group, next to
  hold-position (action = current state); stage-prediction accuracy. Seeded, deterministic.
    <rlc venv>/bin/python tools/pi05/eval_offline.py --ckpt <step dir> --out report.json [--stride 13 --max-episodes 40]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import SKILLS, install_rlc, stage_of
install_rlc()
from crossbot_pi05.policy import make_policy  # noqa: E402
from crossbot_pi05.data import EpisodeCache  # noqa: E402

GROUPS = {"left_arm": list(range(7)), "left_grip": [7], "right_arm": list(range(8, 15)), "right_grip": [15]}
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int, default=13); ap.add_argument("--max-episodes", type=int, default=40)
a = ap.parse_args()
P = make_policy(a.ckpt); cfg = P.cfg
sp = json.load(open(cfg.data.split_file)); cache = EpisodeCache(cfg.data.cache_root, "val", sp["val_all"][: a.max_episodes])
from crossbot_pi05 import CAMERAS
rows = []; e12, e26, h12, h26, stage_ok = [], [], [], [], []
for i, e in enumerate(cache.eps):
    mm = cache.images(i); P.set_task(e["task_index"])
    for t in range(0, e["T"], a.stride):
        P.stage = stage_of(t, e["T"], e["task_index"])
        imgs = {f"observation.images.{cam}": np.asarray(mm[cam][t]) for cam, _ in CAMERAS}
        pred, logits = P.predict_chunk(imgs, e["state"][t])
        gt = cache.chunk(i, t); s = e["state"][t]
        e12.append(np.abs(pred[:12] - gt[:12]).mean(0)); e26.append(np.abs(pred[:26] - gt[:26]).mean(0))
        h12.append(np.abs(s[None] - gt[:12]).mean(0)); h26.append(np.abs(s[None] - gt[:26]).mean(0))
        if logits is not None:
            stage_ok.append(int(np.argmax(logits)) == P.stage)
    rows.append({"episode": e["episode_index"], "skill": SKILLS[e["task_index"]]})
E12, E26, H12, H26 = (np.mean(x, 0) for x in (e12, e26, h12, h26))
rep = {"ckpt": a.ckpt, "anchors": len(e12), "episodes": len(cache.eps), "stride": a.stride,
       "l1_12_mean": float(E12.mean()), "l1_12_hold": float(H12.mean()), "l1_26_mean": float(E26.mean()), "l1_26_hold": float(H26.mean()),
       "groups_12": {g: {"model": float(E12[ix].mean()), "hold": float(H12[ix].mean())} for g, ix in GROUPS.items()},
       "groups_26": {g: {"model": float(E26[ix].mean()), "hold": float(H26[ix].mean())} for g, ix in GROUPS.items()},
       "stage_accuracy": float(np.mean(stage_ok)) if stage_ok else None, "mode": os.environ.get("PI05_MODE", "rlc"), "norm": os.environ.get("PI05_NORM", "zscore_ts"), "per_dim_12": [round(float(x), 5) for x in E12], "ms_last": P.last.get("ms")}
json.dump(rep, open(a.out, "w"), indent=1); print("EVAL " + json.dumps({k: v for k, v in rep.items() if not k.startswith("per_dim")}))
