#!/usr/bin/env python3
"""Make a local SmolVLA checkpoint with max_state_dim / max_action_dim widened (e.g. 32 -> 64) so robots with more
DOFs keep ALL joints instead of being truncated. Only the tensors whose shape depends on these two dims change; the
script lists them in widen_report.json. New input columns are zero (the widened model starts as the pretrained one on
the first 32 dims), new output rows use PyTorch's default Linear init (kaiming-uniform, fixed seed), new bias = 0.
The extra slots have no pretrained meaning, and neither do the first 32 for a new embodiment."""
import argparse, json, math, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser(); ap.add_argument("--src", default="lerobot/smolvla_base"); ap.add_argument("--out", required=True)
ap.add_argument("--state", type=int, default=64); ap.add_argument("--action", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src = Path(snapshot_download(a.src)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.name != "model.safetensors":
        shutil.copy2(f, out / f.name)
cfg = json.loads((src / "config.json").read_text()); old_s, old_a = cfg["max_state_dim"], cfg["max_action_dim"]
cfg["max_state_dim"], cfg["max_action_dim"] = a.state, a.action
(out / "config.json").write_text(json.dumps(cfg, indent=2))
sd = load_file(src / "model.safetensors"); g = torch.Generator().manual_seed(a.seed); report = {"source": a.src, "from": [old_s, old_a], "to": [a.state, a.action], "tensors": {}}
def widen_in(t, new):           # [out, old_in] -> [out, new_in], new columns zero
    w = torch.zeros(t.shape[0], new, dtype=t.dtype); w[:, : t.shape[1]] = t; return w
def widen_out(t, new):          # [old_out, in] -> [new_out, in], new rows default Linear init
    w = torch.empty(new, t.shape[1], dtype=torch.float32); bound = 1 / math.sqrt(t.shape[1])
    w.uniform_(-bound, bound, generator=g); w = w.to(t.dtype); w[: t.shape[0]] = t; return w
for k, v in list(sd.items()):
    if k.endswith("state_proj.weight") and v.shape[1] == old_s:
        sd[k] = widen_in(v, a.state); report["tensors"][k] = [list(v.shape), list(sd[k].shape), "copy first cols, new cols zero"]
    elif k.endswith("action_in_proj.weight") and v.shape[1] == old_a:
        sd[k] = widen_in(v, a.action); report["tensors"][k] = [list(v.shape), list(sd[k].shape), "copy first cols, new cols zero"]
    elif k.endswith("action_out_proj.weight") and v.shape[0] == old_a:
        sd[k] = widen_out(v, a.action); report["tensors"][k] = [list(v.shape), list(sd[k].shape), "copy first rows, new rows default init"]
    elif k.endswith("action_out_proj.bias") and v.shape[0] == old_a:
        b = torch.zeros(a.action, dtype=v.dtype); b[: v.shape[0]] = v; sd[k] = b; report["tensors"][k] = [list(v.shape), list(b.shape), "copy, new zero"]
save_file(sd, out / "model.safetensors", metadata={"format": "pt"})
report["unchanged_tensors"] = len(sd) - len(report["tensors"])
(out / "widen_report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
