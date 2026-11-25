"""Merge a LeRobot pi0.5 LoRA checkpoint into its base model and save it in bf16 for inference.
Usage: PI05_CKPT=<.../pretrained_model> PI05_OUT=<new dir> python merge_lora.py
Fails loudly if the base weights do not load (a Windows console encoding error once made LeRobot
silently return a randomly initialised base).
"""

import os, sys, json, shutil, time, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class
from peft import PeftModel
CK = os.environ["PI05_CKPT"]
OUT = os.environ["PI05_OUT"]
t0 = time.time()
cfg = PreTrainedConfig.from_pretrained(CK); cfg.device = "cpu"; cfg.use_peft = False
base = json.load(open(CK + "/adapter_config.json"))["base_model_name_or_path"]
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    pol = get_policy_class(cfg.type).from_pretrained(base, config=cfg)
log = buf.getvalue(); print(log.encode("ascii", "replace").decode())
assert "without loading pretrained weights" not in log and "Could not load" not in log, "base weights NOT loaded"
m = PeftModel.from_pretrained(pol, CK).merge_and_unload()
print("merged", round(time.time() - t0), "s", type(m).__name__, flush=True)
os.makedirs(OUT, exist_ok=False)
m = m.to(torch.bfloat16)
m.config.dtype = "bfloat16"; m.config.use_peft = False; m.config.device = "cuda"
m.save_pretrained(OUT)
for f in os.listdir(CK):
    if f.startswith("policy_") or f in ("crossbot_action_space.json", "train_config.json", "README.md"):
        shutil.copy(os.path.join(CK, f), OUT)
if os.path.isdir(CK + "/tokenizer"):
    shutil.copytree(CK + "/tokenizer", OUT + "/tokenizer")
c = json.load(open(OUT + "/config.json")); c["dtype"] = "bfloat16"; c["use_peft"] = False; c["device"] = "cuda"
json.dump(c, open(OUT + "/config.json", "w"), indent=2)
json.dump({"source": "pi05_lora60 run5k checkpoint 003000 (Spark), LoRA merged into lerobot/pi05_base, cast to bf16", "merged_at": time.strftime("%Y-%m-%d %H:%M:%S")}, open(OUT + "/MERGE_INFO.json", "w"), indent=1)
print("saved", sorted(os.listdir(OUT)), round(time.time() - t0), "s")
