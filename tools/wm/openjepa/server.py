"""OpenJEPA / LeWM planning server for the Isaac harness (same protocol as tools/eval/policy_server.py).

    ~/Dhruv/envs/lerobot/bin/python tools/wm/openjepa/server.py --config <cfg.json> --port 18820

cfg.json: {"ckpt_dir": <train.py out dir>, "weights": "best.pt", "data": <prepare.py s<k>.npz>, "scene": <scene index>,
           "horizon": 5, "samples": 300, "elites": 30, "iters": 30, "plan_log": <jsonl path>}
Goal image: the last bird's-eye frame of the recorded expert demonstration of the SAME scene (validation or test split),
i.e. goal-image-conditioned planning as in LeWM's evaluation. This is privileged information about the goal state
and is reported as such. Every plan step (FRAMESKIP frames): encode the current bird's-eye frame, run CEM over
HORIZON steps in latent space (cost = squared L2 between the last predicted latent and the goal latent, warm-started
from the previous plan), execute the first step: per frame, target = current arm state + planned delta, gripper =
planned target. The other arm holds its state at skill start.
Protocol: {"op": "hello"} | {"op": "start", "skill", "task"} | {"op": "act", "images", "state"} -> {"action": [16], "ms"} | {"op": "bye"}"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing.connection import Listener
sys.path.insert(0, os.environ.get("OPENJEPA_SRC", os.path.expanduser("~/Dhruv/ext/OpenJEPA")))
from openjepa.wm.lewm import LeWM, LeWMConfig, goal_cost
from openjepa.planners.cem import cem

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--port", type=int, required=True)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key")); a = ap.parse_args()
C = json.load(open(a.config)); KEY = open(a.authkey_file, "rb").read().strip(); DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
meta = json.load(open(os.path.join(C["ckpt_dir"], "meta.json"))); FS, K = meta["frameskip"], meta["history"]
ARM, GRIP = meta["arm_dims"], meta["grip_dim"]; M = np.array(meta["action_stats"]["mean"], np.float32); SD = np.array(meta["action_stats"]["std"], np.float32)
cfg = LeWMConfig(**meta["config"]); model = LeWM(cfg).to(DEV).eval()
model.load_state_dict(torch.load(os.path.join(C["ckpt_dir"], C.get("weights", "best.pt")), map_location=DEV))
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 1, 3, 1, 1)
H, A = int(C.get("horizon", 5)), 8 * FS


def pix(rgb_hw3):  # uint8 (H, W, 3) -> (1, 1, 3, 224, 224) normalized, same resize as prepare.py
    x = torch.from_numpy(np.ascontiguousarray(rgb_hw3[..., :3])).to(DEV).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).round().clamp(0, 255) / 255.0
    return (x[:, None] - MEAN) / STD


d = np.load(C["data"]); hit = np.where(d["ep_scene"] == int(C["scene"]))[0]
assert len(hit) == 1 and d["ep_split"][hit[0]] in ("validation", "test"), (C["scene"], hit)
gi = int(d["ep_start"][hit[0]] + d["ep_len"][hit[0]] - 1); GOAL_RGB = d["frames"][gi].copy(); del d
with torch.no_grad():
    zg = model.encode(((torch.from_numpy(GOAL_RGB).to(DEV).permute(2, 0, 1)[None, None].float() / 255.0) - MEAN) / STD)[0, 0]
plog = open(C["plan_log"], "a") if C.get("plan_log") else None
S = {}


def reset(state):
    S.update(z=[], a=[], queue=[], plan=None, hold=np.asarray(state, np.float64).copy(), n=0)


@torch.no_grad()
def replan(img):
    z = model.encode(pix(img))[0]                      # (1, D)
    S["z"].append(z); S["z"] = S["z"][-K:]
    zh = torch.cat(S["z"], 0)[None]                    # (1, h, D)
    ah = torch.stack(S["a"][-(zh.size(1) - 1):], 0)[None] if zh.size(1) > 1 else torch.zeros(1, 0, A, device=DEV)
    warm = None if S["plan"] is None else torch.cat([S["plan"][1:], torch.zeros(1, A, device=DEV)], 0)
    cost = lambda cand: goal_cost(model.rollout(zh, ah, cand), zg)
    plan = cem(cost, H, A, samples=int(C.get("samples", 300)), iters=int(C.get("iters", 30)), elites=int(C.get("elites", 30)), mean=warm, device=DEV)
    S["plan"] = plan; S["a"].append(plan[0]); S["a"] = S["a"][-(K - 1):] if K > 1 else []
    step = plan[0].float().cpu().numpy().reshape(FS, 8) * SD + M
    S["queue"] = list(step)
    if plog:
        c_now = float((zh[0, -1] - zg).pow(2).sum()); c_plan = float(cost(plan[None]).item())
        plog.write(json.dumps({"t": time.time(), "tick": S["n"], "goal_dist_now": c_now, "goal_dist_planned": c_plan,
                               "delta_maxabs": float(np.abs(step[:, :7]).max()), "grip": float(step[-1, 7])}) + "\n"); plog.flush()


with Listener(("127.0.0.1", a.port), authkey=KEY) as L:
    print("POLICY_SERVER_LISTENING", a.port, json.dumps({"ckpt": C["ckpt_dir"], "scene": C["scene"], "goal_frame": gi, "frameskip": FS, "horizon": H}), flush=True)
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello":
                    conn.send({"ok": True, "name": "lewm_s%d" % meta["skill"], "skills": [str(meta["skill"])]})
                elif op == "start":
                    S.clear(); conn.send({"ok": True})
                elif op == "act":
                    t1 = time.perf_counter(); st = np.asarray(m["state"], np.float64)
                    if "hold" not in S:
                        reset(st)
                    if not S["queue"]:
                        b, sh = m["images"]["observation.images.bird_eye"]
                        replan(np.frombuffer(b, np.uint8).reshape(sh))
                    f = S["queue"].pop(0); out = S["hold"].copy()
                    out[ARM] = st[ARM] + f[:7]; out[GRIP] = float(np.clip(f[7], 0.0, 1.0)); S["n"] += 1
                    conn.send({"action": out.tolist(), "ms": (time.perf_counter() - t1) * 1000})
                elif op == "bye":
                    conn.send({"ok": True}); break
                else:
                    conn.send({"error": f"unknown op {op}"})
        except (EOFError, ConnectionResetError):
            pass
        finally:
            conn.close()
