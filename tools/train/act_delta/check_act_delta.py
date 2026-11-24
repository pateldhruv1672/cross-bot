"""Checks for the delta-state ACT action target (tools/eval/act_delta.py), CPU only, no training.
  A. round trip on validation episodes: decode(encode(action[t:t+L], s[t]), s[t]) == action[t:t+L]
  B. oracle through the inference path: a stub policy whose chunks are the NORMALIZED delta targets of the recorded
     data, unnormalized by the real LeRobot postprocessor built from the delta statistics and decoded by ChunkDecoder
     exactly as tools/eval/policy_server.py does (select_action queue of n_action_steps) -> must equal the recorded actions.
Usage: python check_act_delta.py --root <dataset root> --stats <delta stats json> --ckpt <any ACT pretrained_model> --out <json>"""
import argparse, collections, glob, json, os, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.abspath(os.path.join(HERE, "..", "..", "eval"))]
import act_delta as AD

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--stats", required=True)
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=100)
a = ap.parse_args()
split = json.load(open(os.path.join(a.root, "split.json"))); task = split["tasks"][0]; val = split["per_task"][task]["val"]
df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"]) for f in glob.glob(os.path.join(a.root, "data/*/*.parquet"))])
EP = {e: (np.stack(g.sort_values("frame_index")["observation.state"].values), np.stack(g.sort_values("frame_index")["action"].values))
      for e, g in df[df.episode_index.isin(val)].groupby("episode_index")}
res = {"episodes": val}

# A. round trip (float32 tensors as in training, and float64 numpy)
e32 = e64 = 0.0; n = 0
for e, (S, A) in EP.items():
    for t in range(len(A)):
        ch = A[t:t + a.chunk]; s = S[t]
        d = AD.encode(torch.tensor(ch), torch.tensor(s)); r = AD.decode(d, torch.tensor(s)).numpy()
        e32 = max(e32, float(np.abs(r - ch).max()))
        e64 = max(e64, float(np.abs(AD.decode(AD.encode(ch.astype(np.float64), s), s) - ch).max())); n += 1
    # grippers untouched, arm dims really changed
    d = AD.encode(A[:5].astype(np.float64), S[0]); assert np.allclose(d[:, [7, 15]], A[:5, [7, 15]])
res["A_round_trip"] = {"windows": n, "max_abs_err_float32": e32, "max_abs_err_float64": e64}

# B. oracle through the real postprocessor + ChunkDecoder
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
js = json.load(open(a.stats)); dst = AD.stats_from_json(js["action_delta_state"])
cfg = PreTrainedConfig.from_pretrained(a.ckpt); cfg.device = "cpu"
base = json.load(open(os.path.join(a.root, "meta", "stats.json")))
stats = {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in base.items() if k in ("observation.state",)}
stats["action"] = dst
for k in cfg.input_features:
    if k.startswith("observation.images."):
        stats[k] = {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32)}
pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
mean, std = torch.tensor(dst["mean"]), torch.tensor(dst["std"]); eps = 1e-8


class StubACT:
    def __init__(self, S, A, L):
        self.S, self.A, self.L, self.t = S, A, L, 0; self._action_queue = collections.deque(); self.config = cfg
    def select_action(self, _batch):
        if len(self._action_queue) == 0:
            ch = self.A[self.t:self.t + self.L]
            ch = np.concatenate([ch, np.repeat(ch[-1:], self.L - len(ch), 0)]) if len(ch) < self.L else ch   # loader-style padding
            d = AD.encode(torch.tensor(ch, dtype=torch.float32), torch.tensor(self.S[self.t], dtype=torch.float32))
            self._action_queue.extend(((d - mean) / (std + eps))[: cfg.n_action_steps].unsqueeze(1))
        self.t += 1
        return self._action_queue.popleft()


worst = 0.0; per_ep = {}
for e, (S, A) in EP.items():
    pol = StubACT(S, A, a.chunk); dec = AD.ChunkDecoder({"target": "delta_state", "delta_state_index": AD.DELTA_STATE_INDEX}, pol); dec.reset()
    errs = []
    for t in range(len(A)):
        dec.before(pol, S[t])
        y = dec.after(post(pol.select_action(None)).squeeze(0).float().numpy())
        errs.append(float(np.abs(y - A[t]).max()))
    per_ep[str(e)] = max(errs); worst = max(worst, max(errs))
res["B_oracle_decode"] = {"max_abs_err_vs_recorded_action": worst, "per_episode": per_ep, "n_action_steps": cfg.n_action_steps,
                          "note": "float32 unnormalize/normalize round trip; tolerance 1e-4 rad"}
# C. the training loader path: DeltaLeRobotDataset through a real torch DataLoader (which uses the batched
#    __getitems__ in LeRobot 0.7; a first version only overrode __getitem__ and trained on absolute targets)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
meta = LeRobotDatasetMetadata("dhruv1672/crossbot-serve100-rgb-train", root=a.root)
dts = resolve_delta_timestamps(cfg, meta); eps_c = val[:2]
plain = LeRobotDataset("dhruv1672/crossbot-serve100-rgb-train", root=a.root, episodes=eps_c, delta_timestamps=dts)
wrapped = AD.make_delta(LeRobotDataset("dhruv1672/crossbot-serve100-rgb-train", root=a.root, episodes=eps_c, delta_timestamps=dts), dst)
idx = list(range(0, len(plain), max(1, len(plain) // 16)))[:16]
dl = torch.utils.data.DataLoader(torch.utils.data.Subset(wrapped, idx), batch_size=8, num_workers=0)
got = torch.cat([b["action"] for b in dl]); ref = torch.stack([AD.encode(plain[i]["action"], plain[i]["observation.state"]) for i in idx])
single = torch.stack([wrapped[i]["action"] for i in idx])
res["C_loader"] = {"frames": len(idx), "dataloader_vs_encode_max_abs": float((got - ref).abs().max()),
                   "getitem_vs_encode_max_abs": float((single - ref).abs().max()), "stats_mean_is_delta": bool(np.allclose(wrapped.meta.stats["action"]["mean"], dst["mean"]))}
res["pass"] = bool(e32 < 1e-5 and e64 < 1e-12 and worst < 1e-4 and res["C_loader"]["dataloader_vs_encode_max_abs"] < 1e-6
                   and res["C_loader"]["getitem_vs_encode_max_abs"] < 1e-6 and res["C_loader"]["stats_mean_is_delta"])
json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, default=str))
