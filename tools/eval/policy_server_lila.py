"""Cross-Bot policy server, LiLa-WAM backend. Same protocol as tools/eval/policy_server.py (so tools/eval/policy_client.py
works unchanged); runs in the LiLa-WAM venv (~/Dhruv/wam/venv-cu132), not the LeRobot env.

    ~/Dhruv/wam/venv-cu132/bin/python tools/eval/policy_server_lila.py --config <server.json> --port 18790
server.json: {"name": "lila_wam", "device": "cuda", "run_dir": ".../runs/lila_xarm_serve100_v1", "ckpt": "ema_best.pt",
              "skills": {"1": "s1_table_to_outlet", "2": "s2_press_button", "3": "s3_outlet_to_handover", "4": "s4_handover_to_tray"},
              "seed": 0}
  {"op": "hello"} -> {"ok", "name", "skills"};  {"op": "start", "skill": k, "task": str} -> selects skill k's task-condition
  vector and clears the action queue;  {"op": "act", "images": {dataset_key: [bytes, [H, W, 3]]}, "state": [16]}
  -> {"action": [16], "ms"}  (one action per call; a new chunk is predicted every action_execution_horizon calls)."""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing.connection import Listener
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wam"))
from lila_policy import LilaPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--port", type=int, default=18790)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
a = ap.parse_args()
C = json.load(open(a.config)); KEY = open(a.authkey_file, "rb").read().strip()
P = LilaPolicy(C["run_dir"], C.get("ckpt", "ema_best.pt"), C.get("device", "cuda"), int(C.get("seed", 0)))
print(json.dumps({"loaded": C["run_dir"], "ckpt": C.get("ckpt"), "info": P.ckpt_info, "chunk": P.L, "execute": P.H}), flush=True)
with Listener(("127.0.0.1", a.port), authkey=KEY) as L:
    print("POLICY_SERVER_LISTENING", a.port, flush=True)
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello":
                    conn.send({"ok": True, "name": C.get("name", "lila_wam"), "skills": sorted(C["skills"])})
                elif op == "start":
                    P.set_task(C["skills"][str(m["skill"])]); conn.send({"ok": True})
                elif op == "act":
                    t0 = time.perf_counter()
                    imgs = {k: np.frombuffer(b, np.uint8).reshape(sh) for k, (b, sh) in m["images"].items()}
                    act = P.act(imgs, np.asarray(m["state"], np.float32))
                    conn.send({"action": [float(x) for x in act], "ms": round((time.perf_counter() - t0) * 1e3, 1)})
                elif op == "bye":
                    conn.send({"ok": True}); break
                else:
                    conn.send({"error": f"unknown op {op}"})
        except EOFError:
            pass
        finally:
            conn.close()
