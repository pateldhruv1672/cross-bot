"""Offline check of a merged pi0.5 policy: replay recorded training episodes, compare executed actions with the
recorded ones (deploy MAE) and with holding still (hold MAE). NAS = executed steps per prediction.
Usage: PI05_MERGED=<dir> CROSSBOT_DATA=<lerobot root> PI05_EPISODES=<json {skill: [episodes]}> NAS=50 python offline_check.py
"""

import os, sys, json, time, numpy as np, torch
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import act_delta as AD
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset
CK = os.environ["PI05_MERGED"]
ROOT = os.environ["CROSSBOT_DATA"]
PER = json.load(open(os.environ["PI05_EPISODES"]))
cfg = PreTrainedConfig.from_pretrained(CK); cfg.device = "cuda"
NAS = int(os.environ.get("NAS", "50")); cfg.n_action_steps = NAS; print("n_action_steps", NAS)
t0 = time.time()
pol = get_policy_class(cfg.type).from_pretrained(CK, config=cfg).to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=CK, preprocessor_overrides={"device_processor": {"device": "cuda"}})
DEC = AD.ChunkDecoder(AD.read_sidecar(CK), pol)
print("loaded", round(time.time() - t0), "s, VRAM GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), "dtype", next(pol.parameters()).dtype, flush=True)
tasks = {"pick_cup_and_place_under_outlet": "pick up the cup from the table and place it under the coffee outlet", "press_button": "press the one cup button",
         "take_cup_from_machine_and_place_on_table": "take the cup out from under the outlet and put it on the handover spot on the table",
         "pick_cup_and_place_on_tray": "pick up the cup from the handover spot and place it on the tray"}
res = {}
for sk, eps in PER.items():
    ep = eps[0]
    ds = LeRobotDataset("dhruv1672/crossbot-serve100-rgb-train", root=ROOT, episodes=[ep])
    pol.reset(); DEC.reset()
    dep, hold, lat = [], [], []
    for i in range(min(len(ds), 100)):
        it = ds[i]
        x = {k: it[k].unsqueeze(0) for k in it if k.startswith("observation.images.")}
        st = it["observation.state"].numpy(); x["observation.state"] = torch.as_tensor(DEC.model_state(st, tasks[sk]), dtype=torch.float32).unsqueeze(0); x["task"] = [tasks[sk]]
        t1 = time.time()
        with torch.inference_mode():
            DEC.before(pol, st); a = DEC.after(post(pol.select_action(pre(x))).squeeze(0).float().cpu().numpy())
        lat.append(time.time() - t1)
        gt = it["action"].numpy()
        arm = [0, 1, 2, 3, 4, 5, 6] if sk in ("pick_cup_and_place_under_outlet", "take_cup_from_machine_and_place_on_table") else [8, 9, 10, 11, 12, 13, 14]
        if sk == "press_button": arm = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
        dep.append(np.abs(a[arm] - gt[arm]).mean()); hold.append(np.abs(st[arm] - gt[arm]).mean())
    res[sk] = {"episode": ep, "frames": len(dep), "deploy_mae_rad": round(float(np.mean(dep)), 4), "hold_mae_rad": round(float(np.mean(hold)), 4),
               "chunk_ms_median": round(1000 * float(np.median([l for l in lat if l > 0.05] or [0])), 0)}
    print(sk, res[sk], flush=True)
res["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(res, open(os.path.join(CK, f"offline_check_nas{NAS}.json"), "w"), indent=1)
print("DONE", res["vram_peak_gb"])
