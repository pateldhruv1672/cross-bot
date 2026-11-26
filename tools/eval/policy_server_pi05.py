"""Cross-Bot policy server, pi0.5 (RLC recipe) backend. Same protocol as tools/eval/policy_server.py, so
tools/eval/policy_client.py works unchanged. Runs in the RLC venv (JAX).
    <rlc venv>/bin/python tools/eval/policy_server_pi05.py --ckpt <checkpoint step dir> --port 18797
  {"op": "hello"} -> {"ok", "name", "skills"};  {"op": "start", "skill": "1".."4"} -> selects the task embedding,
  resets stage tracking, inpainting and the action queue;  {"op": "act", "images": {dataset_key: [bytes, [H, W, 3]]},
  "state": [16]} -> {"action": [16], "ms", "stage"}  (a new 30-step chunk every 26 calls)."""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing.connection import Listener
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pi05"))
from crossbot_pi05 import SKILLS  # noqa: E402
from crossbot_pi05.policy import make_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=18797)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
ap.add_argument("--num-steps", type=int, default=20); ap.add_argument("--no-inpaint", action="store_true"); ap.add_argument("--no-voting", action="store_true")
a = ap.parse_args()
KEY = open(a.authkey_file, "rb").read().strip()
P = make_policy(a.ckpt, num_steps=a.num_steps, inpaint=not a.no_inpaint, stage_voting=not a.no_voting)   # PI05_MODE=openpi: arm B
print(json.dumps({"loaded": a.ckpt, "execute": P.execute, "keep": P.keep, "inpaint": P.inpaint, "voting": P.voting}), flush=True)
with Listener(("127.0.0.1", a.port), authkey=KEY) as L:
    print("POLICY_SERVER_LISTENING", a.port, flush=True)
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello":
                    conn.send({"ok": True, "name": "pi05_rlc_xarm", "skills": [str(i + 1) for i in range(len(SKILLS))]})
                elif op == "start":
                    P.set_task(int(m["skill"]) - 1); conn.send({"ok": True})
                elif op == "act":
                    t0 = time.perf_counter()
                    imgs = {k: np.frombuffer(b, np.uint8).reshape(sh) for k, (b, sh) in m["images"].items()}
                    act = P.act(imgs, np.asarray(m["state"], np.float32))
                    conn.send({"action": [float(x) for x in act], "ms": round((time.perf_counter() - t0) * 1e3, 1), "stage": P.stage})
                elif op == "bye":
                    conn.send({"ok": True}); break
                else:
                    conn.send({"error": f"unknown op {op}"})
        except EOFError:
            pass
        finally:
            conn.close()
