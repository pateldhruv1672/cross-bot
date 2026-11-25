"""Offline check of an ACT skill checkpoint on held-out validation episodes (no simulator).
For each validation episode of the skill, feeds the RECORDED observations frame by frame and compares the policy's
actions with the recorded actions, per joint, against a hold-position baseline (action = current state).
Two modes:
  deploy  : policy.select_action every frame, exactly as served (queue of n_action_steps; chunk refreshed every
            n_action_steps frames) -> what the closed loop would command if the observations matched the dataset.
  fresh   : first action of a freshly predicted chunk at every --stride-th frame (upper bound on per-step accuracy).
Usage (CPU only): CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 16-19 python offline_act_check.py --ckpt <pretrained_model>
       --root <dataset root> --skill 1 --out <json>"""
import argparse, json, os, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True); ap.add_argument("--repo-id", default="dhruv1672/crossbot-serve100-rgb-train")
ap.add_argument("--skill", type=int, default=1); ap.add_argument("--episodes", default="", help="comma list; default = split.json val of the skill")
ap.add_argument("--stride", type=int, default=5); ap.add_argument("--n-action-steps", type=int, default=0, help="override how many predicted steps are executed before re-predicting (0 = checkpoint value)"); ap.add_argument("--max-eps", type=int, default=10); ap.add_argument("--out", required=True)
ap.add_argument("--dump-obs", default="", help="optional .npz: first episode's uint8 frames/state/actions for the server replay check")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import act_delta as AD

split = json.load(open(os.path.join(a.root, "split.json")))
task = split["tasks"][a.skill - 1]
eps = [int(x) for x in a.episodes.split(",")] if a.episodes else split["per_task"][task]["val"][: a.max_eps]
cfg = PreTrainedConfig.from_pretrained(a.ckpt); cfg.device = "cpu"
if a.n_action_steps: cfg.n_action_steps = a.n_action_steps
pol = get_policy_class(cfg.type).from_pretrained(a.ckpt, config=cfg); pol.to("cpu").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt, preprocessor_overrides={"device_processor": {"device": "cpu"}})
INFO = AD.read_sidecar(a.ckpt); DEC = AD.ChunkDecoder(INFO, pol)     # delta_state checkpoints: decode exactly as the server does
ds = LeRobotDataset(a.repo_id, root=a.root, episodes=eps)
names = ds.meta.features["action"]["names"]
img_keys = [k for k in ds.meta.features if k.startswith("observation.images.")]
print(json.dumps({"ckpt": a.ckpt, "skill": a.skill, "task": task, "episodes": eps, "frames": len(ds), "fps": ds.meta.fps,
                  "n_action_steps": cfg.n_action_steps, "chunk": cfg.chunk_size, "img_keys": img_keys,
                  "policy_inputs": list(cfg.input_features), "action_target": INFO.get("target")}), flush=True)

def batch(item):
    x = {k: item[k].unsqueeze(0) for k in img_keys}
    x["observation.state"] = item["observation.state"].unsqueeze(0); x["task"] = [task]
    return x

res = {"episodes": {}, "names": names}
E_dep, E_hold, E_fresh, E_hold_f = [], [], [], []
ep_index = np.asarray(ds.hf_dataset["episode_index"]) if hasattr(ds, "hf_dataset") else None
t0 = time.time(); dumped = False
for e in eps:
    idx = [i for i in range(len(ds)) if int(ds.hf_dataset[i]["episode_index"]) == e] if ep_index is None else np.nonzero(ep_index == e)[0].tolist()
    pol.reset(); DEC.reset(); pre.reset() if hasattr(pre, "reset") else None
    dep, hold, fresh, holdf, gt, pr = [], [], [], [], [], []
    dump = {"imgs": {k: [] for k in img_keys}, "state": [], "act": [], "deploy": []}
    for j, i in enumerate(idx):
        it = ds[i]; x = batch(it); act_gt = it["action"].numpy(); st = it["observation.state"].numpy()
        with torch.inference_mode():
            DEC.before(pol, st)
            y = DEC.after(post(pol.select_action(pre(x))).squeeze(0).float().numpy())
            if j % a.stride == 0:
                chunk = pol.predict_action_chunk(pre(x)) if hasattr(pol, "predict_action_chunk") else None
                if chunk is not None:
                    f0 = post(chunk[:, 0]).squeeze(0).float().numpy()
                    f0 = AD.decode(f0, st, INFO["delta_state_index"]) if INFO.get("target") == "delta_state" else f0
                    fresh.append(np.abs(f0 - act_gt)); holdf.append(np.abs(st - act_gt))
        dep.append(np.abs(y - act_gt)); hold.append(np.abs(st - act_gt)); gt.append(act_gt); pr.append(y)
        if a.dump_obs and not dumped and j < 60:
            for k in img_keys:
                dump["imgs"][k].append((it[k].numpy().transpose(1, 2, 0) * 255.0 + 0.5).clip(0, 255).astype(np.uint8))
            dump["state"].append(st); dump["act"].append(act_gt); dump["deploy"].append(y)
    if a.dump_obs and not dumped:
        np.savez_compressed(a.dump_obs, **{f"img__{k}": np.stack(v) for k, v in dump["imgs"].items()}, state=np.stack(dump["state"]),
                            act=np.stack(dump["act"]), deploy=np.stack(dump["deploy"]), episode=e, task=task); dumped = True
    dep, hold = np.stack(dep), np.stack(hold); gt, pr = np.stack(gt), np.stack(pr)
    E_dep.append(dep); E_hold.append(hold)
    if fresh: E_fresh.append(np.stack(fresh)); E_hold_f.append(np.stack(holdf))
    # gripper closes in the recording? (left gripper > 0.5 at any frame) and in the policy output?
    res["episodes"][str(e)] = {"frames": len(idx), "deploy_mae": dep.mean(0).round(4).tolist(), "hold_mae": hold.mean(0).round(4).tolist(),
                               "deploy_mae_arm_left": float(dep[:, :7].mean()), "hold_mae_arm_left": float(hold[:, :7].mean()),
                               "gt_left_grip_max": float(gt[:, 7].max()), "pred_left_grip_max": float(pr[:, 7].max()),
                               "final_err_left_arm_rad": float(np.abs(pr[-1, :7] - gt[-1, :7]).mean())}
    print(json.dumps({"ep": e, **{k: v for k, v in res["episodes"][str(e)].items() if not isinstance(v, list)}, "t": round(time.time() - t0)}), flush=True)

def agg(L):
    A = np.concatenate(L); return A.mean(0).round(4).tolist()
res["deploy_mae"] = agg(E_dep); res["hold_mae"] = agg(E_hold)
if E_fresh: res["fresh_mae"] = agg(E_fresh); res["hold_mae_at_fresh_frames"] = agg(E_hold_f)
res["summary"] = {"deploy_arm_left": float(np.mean(res["deploy_mae"][:7])), "hold_arm_left": float(np.mean(res["hold_mae"][:7])),
                  "fresh_arm_left": float(np.mean(res["fresh_mae"][:7])) if E_fresh else None,
                  "deploy_grip_left": res["deploy_mae"][7], "hold_grip_left": res["hold_mae"][7]}
res["wall_s"] = round(time.time() - t0)
json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res["summary"]))
