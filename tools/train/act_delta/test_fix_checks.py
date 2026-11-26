"""Checks run on the laptop CPU 2026-11-25 for the data fix (act_delta.py): canon numpy==torch, sim-vs-recorded state at
stage starts, tail sampler length/counts, dataset transform round trip, state noise, pickling, decoder model_state, idle mask.
Paths are the laptop layout; adapt before reuse."""

import json, glob, os, sys, pickle, numpy as np, torch
FT = r"C:/Users/Dhruv/robotics/pi05_eval/fixtest"; sys.path.insert(0, FT + "/tools/eval")
import act_delta as AD
ROOT = r"C:/Users/Dhruv/robotics/crossbot_train/data/crossbot-serve100-rgb-train"
F = json.load(open(r"C:/Users/Dhruv/robotics/pi05_eval/fix_stats_train60.json"))
cen = {int(k): v for k, v in F["centers"].items()}
print("centers", {k: round(v, 2) for k, v in cen.items()})
# 1 numpy vs torch
x = np.random.uniform(-9, 9, (100, 16)); a = AD.canon_state(x, cen); b = AD.canon_state(torch.tensor(x), cen).numpy()
print("1 numpy==torch", np.allclose(a, b), "| canon is a 2pi shift:", np.allclose(np.mod(a - x + np.pi, 2 * np.pi) - np.pi, 0, atol=1e-9))
# 2 sim vs recorded at the same scene/stage start
import pandas as pd
df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"]) for f in sorted(glob.glob(ROOT + "/data/*/*.parquet"))])
first = {788: 396, 700: 352, 233: 116, 55: 52, 246: 132}
for f in sorted(glob.glob(r"C:/Users/Dhruv/robotics/northstar-laptop-runs/pi05_003000/*/obs0_*.npz")):
    run = os.path.basename(os.path.dirname(f)); k = int(run[1]); sc = int(run.split("_")[1]); ep = first[sc] + k - 1
    sim = np.load(f)["observation__state"].astype(np.float64)
    rec = np.stack(df[df.episode_index == ep].sort_values("frame_index")["observation.state"].values)[0].astype(np.float64)
    print("2", run, "max |sim-rec| raw %.3f -> canonical %.3f rad" % (np.abs(sim - rec).max(), np.abs(AD.canon_state(sim, cen) - AD.canon_state(rec, cen)).max()))
# 3 tail sampler
from lerobot.datasets.sampler import EpisodeAwareSampler as E
T = AD.tail_sampler_class(E, 15, 3)
s = T([0, 100], [100, 250], shuffle=True, seed=1); idx = list(iter(s)); c = np.bincount(idx, minlength=250)
print("3 len", len(idx), "(expect 340) | tail count", c[85], c[249], "body count", c[10], c[120], "| eval sampler len", len(list(iter(T([0, 100], [100, 250], shuffle=False)))))
# 4 dataset transform on a real episode
from lerobot.datasets.lerobot_dataset import LeRobotDataset
dt = {"action": [k / 15 for k in range(50)]}
raw = LeRobotDataset("dhruv1672/crossbot-serve100-rgb-train", root=ROOT, episodes=[398], delta_timestamps=dt)
r5 = raw[5]; ds = LeRobotDataset("dhruv1672/crossbot-serve100-rgb-train", root=ROOT, episodes=[398], delta_timestamps=dt)
st = {k: np.asarray(v) for k, v in F["state_stats"].items()}
AD.make_delta(ds, {k: np.zeros(16) for k in ("min", "max", "mean", "std")}); AD.make_fix(ds, F["centers"], F["state_stats"], 0.0, F["idle_mask"])
f5 = ds[5]
print("4 class", type(ds).__name__, "| decode(action, raw state) == raw chunk:", bool(torch.allclose(AD.decode(f5["action"], r5["observation.state"]), r5["action"], atol=1e-5)),
      "| state == idle_mask(canon(raw)):", bool(torch.allclose(f5["observation.state"], AD.idle_mask(AD.canon_state(r5["observation.state"], cen), F["idle_mask"], r5["task"]))), "| task", r5["task"][:30], "| stats replaced:", np.allclose(np.asarray(ds.meta.stats["observation.state"]["q50"]), st["q50"]))
ds._crossbot_fix["state_noise"] = 0.02; g = [ds[5]["observation.state"] for _ in range(200)]; dev = torch.stack(g) - f5["observation.state"]
print("4 noise std arm %.4f grip %.4f" % (float(dev[:, AD.ARM_DIMS].std()), float(dev[:, [7, 15]].abs().max())), "| batched path", type(ds.__getitems__([1, 2])[0]["action"]).__name__)
ds._crossbot_fix["state_noise"] = 0.0
pickle.loads(pickle.dumps(ds)); print("4 pickle ok (spawn workers)")
# 5 decoder model_state
info = {"target": "delta_state", "state_canon": {"centers": F["centers"], "idle_mask": F["idle_mask"]}}
class P: _action_queue = []; config = type("c", (), {"temporal_ensemble_coeff": None})()
D = AD.ChunkDecoder(info, P()); sv = np.load(glob.glob(r"C:/Users/Dhruv/robotics/northstar-laptop-runs/pi05_003000/s3_788/obs0_s3.npz")[0])["observation__state"]
print("5 model_state canonical:", np.allclose(D.model_state(sv, "take the cup out from under the outlet and put it on the handover spot on the table"), AD.idle_mask(AD.canon_state(sv, cen), F["idle_mask"], "take the cup out from under the outlet and put it on the handover spot on the table")), "| no-fix checkpoint unchanged:", np.allclose(AD.ChunkDecoder({"target": "delta_state"}, P()).model_state(sv), sv))

# 6 idle mask removes the S4 left-arm mismatch
TR = "pick up the cup from the handover spot and place it on the tray"
for run, ep in (("s4_700", 355), ("s4_788", 399)):
    sim = np.load(glob.glob(rf"C:/Users/Dhruv/robotics/northstar-laptop-runs/pi05_003000/{run}/obs0_*.npz")[0])["observation__state"].astype(np.float64)
    rec = np.stack(df[df.episode_index == ep].sort_values("frame_index")["observation.state"].values)[0].astype(np.float64)
    m = lambda s: AD.idle_mask(AD.canon_state(s, cen), F["idle_mask"], TR)
    print("6", run, "model-input max |sim-rec|: raw %.3f -> fixed %.3f rad" % (np.abs(sim - rec).max(), np.abs(m(sim) - m(rec)).max()))
print("idle", {t[:25]: v["acting_arm"] for t, v in F["idle_mask"].items()})
