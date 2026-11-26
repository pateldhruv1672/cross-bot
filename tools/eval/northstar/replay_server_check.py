"""Replay recorded validation observations through tools/eval/policy_server.py, exactly as the harness sends them
(dataset keys, uint8 HxWx3 bytes, 16-d state, op start/act), and compare with the direct model output saved by
offline_act_check.py --dump-obs (same frames, same order, policy reset at frame 0). CPU only.
Usage: python replay_server_check.py --npz <dump.npz> --ckpt <pretrained_model> --port 18799 --out <json>"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np
from multiprocessing.connection import Client

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=18799)
ap.add_argument("--out", required=True); ap.add_argument("--skill", type=int, default=1)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
a = ap.parse_args()
D = np.load(a.npz)
cfg = {"name": "act", "device": "cpu", "skills": {str(a.skill): {"ckpt": a.ckpt, "rename_map": {}}}}
cf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(cfg, cf); cf.close()
here = os.path.dirname(os.path.abspath(__file__))
srv = subprocess.Popen([sys.executable, os.path.join(here, "..", "policy_server.py"), "--config", cf.name, "--port", str(a.port),
                        "--authkey-file", a.authkey_file], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    t0 = time.time()
    while True:
        line = srv.stdout.readline()
        if "POLICY_SERVER_LISTENING" in line:
            break
        if srv.poll() is not None or time.time() - t0 > 300:
            raise RuntimeError("server did not start: " + line)
    key = open(a.authkey_file, "rb").read().strip()
    conn = Client(("127.0.0.1", a.port), authkey=key); conn.send({"op": "hello"}); hello = conn.recv()
    conn.send({"op": "start", "skill": a.skill, "task": str(D["task"])}); conn.recv()
    keys = [k[5:] for k in D.files if k.startswith("img__")]
    out = []
    for j in range(D["state"].shape[0]):
        imgs = {k: [np.ascontiguousarray(D["img__" + k][j]).tobytes(), list(D["img__" + k][j].shape)] for k in keys}
        conn.send({"op": "act", "state": D["state"][j].astype(float).tolist(), "images": imgs}); r = conn.recv()
        out.append(r["action"])
    conn.send({"op": "bye"}); conn.recv(); conn.close()
    srv_a = np.asarray(out); direct = D["deploy"]; gt = D["act"]
    diff = np.abs(srv_a - direct)
    res = {"frames": len(out), "episode": int(D["episode"]), "server_vs_direct_max_abs": float(diff.max()), "server_vs_direct_mean_abs": float(diff.mean()),
           "per_joint_max_abs": diff.max(0).round(6).tolist(), "server_vs_recorded_mae_left_arm": float(np.abs(srv_a - gt)[:, :7].mean()),
           "direct_vs_recorded_mae_left_arm": float(np.abs(direct - gt)[:, :7].mean()), "hello": hello}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))
finally:
    srv.terminate(); srv.wait(10); os.unlink(cf.name)
