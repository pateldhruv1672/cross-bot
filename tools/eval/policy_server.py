"""Cross-Bot policy server (LeRobot env, DGX Spark). Serves trained LeRobot policies to the Isaac rollout client.

    ~/Dhruv/envs/lerobot/bin/python tools/eval/policy_server.py --config <server.json> --port 18790

server.json: {"name": "act", "device": "cuda", "skills": {"1": {"ckpt": ".../pretrained_model", "rename_map": {}}, ...}}
  or {"name": "smolvla", "all": {"ckpt": ..., "rename_map": {...}}} (one language-conditioned model for every skill).
Protocol (multiprocessing.connection, localhost, authkey file chmod 600): plain dicts, arrays as raw bytes, so the
Isaac Python (3.11) and LeRobot Python (3.12, other numpy) never unpickle each other's numpy objects.
  {"op": "hello"} -> {"ok", "name", "skills"}
  {"op": "start", "skill": k, "task": str} -> resets the policy's action queue for skill k
  {"op": "act", "images": {dataset_key: [bytes, [H, W, 3]]}, "state": [16]} -> {"action": [16], "ms"}
Checkpoints trained with the delta-state action target (sidecar crossbot_action_space.json, tools/eval/act_delta.py)
are decoded here: the server adds the state at the chunk start back to the unnormalized prediction. Absolute checkpoints
(no sidecar) are served unchanged.
Inputs use the DATASET keys (observation.images.left_wrist/right_wrist/bird_eye, observation.state); the server applies the
training rename map (camera1/2/3, base_0_rgb, ...) unless the saved preprocessor already does.
Optional spec key "dump_obs": path prefix; the first observation after each start is saved to <prefix>_s<k>.npz."""
import argparse, json, os, time
import numpy as np, torch
from multiprocessing.connection import Listener
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_delta as AD

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--port", type=int, default=18790)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
a = ap.parse_args()
C = json.load(open(a.config)); DEV = C.get("device", "cuda")
KEY = open(a.authkey_file, "rb").read().strip()
CACHE = {}



def load_policy(ck, cfg):
    """Full checkpoints load directly. LoRA checkpoints (adapter_config.json, Dhruv 2026-11-24: SmolVLA and pi0.5 are
    LoRA fine-tuned) load the frozen base named in the adapter config with this run's config (features, normalization
    shapes), then apply the saved adapter and merge it for inference."""
    import os
    cls = get_policy_class(cfg.type)
    if not os.path.exists(os.path.join(ck, "adapter_config.json")):
        return cls.from_pretrained(ck, config=cfg)
    from peft import PeftConfig as _PC, PeftModel
    base = _PC.from_pretrained(ck).base_model_name_or_path
    cfg.use_peft = False
    pol = cls.from_pretrained(base, config=cfg)
    pm = PeftModel.from_pretrained(pol, ck)
    return pm.merge_and_unload()


def _has_rename(pre):
    for s in getattr(pre, "steps", []):
        m = getattr(s, "rename_map", None)
        if m:
            return True
    return False


def load(spec):
    ck = spec["ckpt"]
    if ck not in CACHE:
        cfg = PreTrainedConfig.from_pretrained(ck); cfg.device = DEV
        if spec.get("n_action_steps"): cfg.n_action_steps = int(spec["n_action_steps"])   # execute only the first N predicted steps, then re-predict
        pol = load_policy(ck, cfg); pol.to(DEV).eval()
        pre, post = make_pre_post_processors(cfg, pretrained_path=ck, preprocessor_overrides={"device_processor": {"device": DEV}})
        rm = {} if _has_rename(pre) else (spec.get("rename_map") or {})
        dec = AD.ChunkDecoder(AD.read_sidecar(ck), pol)
        CACHE[ck] = (pol, pre, post, rm, dec)
        print(json.dumps({"loaded": ck, "type": cfg.type, "manual_rename": rm, "n_action_steps": getattr(cfg, "n_action_steps", None),
                          "action_target": dec.info.get("target")}), flush=True)
    return CACHE[ck]


def spec_for(k):
    return C["all"] if "all" in C else C["skills"][str(k)]


cur = {"k": None, "task": None}
with Listener(("127.0.0.1", a.port), authkey=KEY) as L:
    print("POLICY_SERVER_LISTENING", a.port, flush=True)
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello":
                    conn.send({"ok": True, "name": C.get("name"), "skills": sorted(C.get("skills", {"all": 1}))})
                elif op == "start":
                    pol, pre, post, rm, dec = load(spec_for(m["skill"])); pol.reset(); dec.reset(); pre.reset() if hasattr(pre, "reset") else None
                    cur.update(k=m["skill"], task=m["task"], dumped=False); conn.send({"ok": True})
                elif op == "act":
                    t0 = time.perf_counter(); pol, pre, post, rm, dec = load(spec_for(cur["k"]))
                    obs = {rm.get(k, k): np.frombuffer(b, np.uint8).reshape(sh).copy() for k, (b, sh) in m["images"].items()}
                    obs["observation.state"] = np.asarray(dec.model_state(m["state"], cur["task"]), np.float32)   # canonical state if trained with the data fix
                    dump = spec_for(cur["k"]).get("dump_obs")          # debugging: save the first observation of each skill
                    if dump and not cur.get("dumped"):
                        np.savez_compressed(f"{dump}_s{cur['k']}.npz", **{k.replace(".", "__"): v for k, v in obs.items()}); cur["dumped"] = True
                    x = prepare_observation_for_inference(obs, torch.device(DEV), task=cur["task"], robot_type="xarm7_bimanual")
                    dec.before(pol, m["state"])                 # delta checkpoints: remember s[t] when a new chunk is predicted
                    with torch.inference_mode():
                        act = post(pol.select_action(pre(x)))
                    act = dec.after(act.squeeze(0).float().cpu().numpy()).tolist()
                    conn.send({"action": act, "ms": round((time.perf_counter() - t0) * 1e3, 1)})
                elif op == "bye":
                    conn.send({"ok": True}); break
                else:
                    conn.send({"error": f"unknown op {op}"})
        except EOFError:
            pass
        finally:
            conn.close()
