"""Unit check for the LiLa-WAM policy server against recorded VALIDATION frames (no simulation).
For a few frames of held-out episodes: decode the raw 480x848 source frames from the LeRobot dataset, send them through
the real server protocol (fresh `start` per frame so each answer is the first step of a new chunk), and compare with
  (a) the recorded action at that frame, (b) a hold-position baseline (action = current state),
  (c) the same model run directly on the converted HDF5 image (checks the server's image path equals training's).
    python tools/wam/check_policy_server.py --server-config s.json --port 18799 --out report.json"""
import argparse, json, os, sys, subprocess, time, secrets, glob
import numpy as np, pandas as pd, h5py, cv2
from multiprocessing.connection import Client
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from convert_xarm_lerobot import decode_episode_frames, CAMS, SKILLS  # noqa: E402
from lila_data import read_state_action  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--server-config", required=True); ap.add_argument("--port", type=int, default=18799)
ap.add_argument("--src", default=os.path.expanduser("~/Dhruv/data/crossbot-serve100-rgb"))
ap.add_argument("--conv", default=os.path.expanduser("~/Dhruv/wam/data/xarm_serve100"))
ap.add_argument("--out", required=True); ap.add_argument("--frames-per-ep", type=int, default=3)
a = ap.parse_args()
keyf = os.path.join(os.path.dirname(a.out), ".check_key"); open(keyf, "wb").write(secrets.token_hex(16).encode()); os.chmod(keyf, 0o600)
srv = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "eval", "policy_server_lila.py"), "--config", a.server_config,
                        "--port", str(a.port), "--authkey-file", keyf], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    while True:
        line = srv.stdout.readline()
        if not line:
            raise RuntimeError("server exited")
        if "POLICY_SERVER_LISTENING" in line:
            break
    split = json.load(open(os.path.join(a.src, "split.json")))
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.src, "meta/episodes/*/*.parquet")))]).set_index("episode_index", drop=False)
    sys.path.insert(0, HERE); from lila_policy import LilaPolicy
    sc = json.load(open(a.server_config)); direct = LilaPolicy(sc["run_dir"], sc.get("ckpt", "ema_best.pt"), sc.get("device", "cuda"), int(sc.get("seed", 0)))
    conn = Client(("127.0.0.1", a.port), authkey=open(keyf, "rb").read().strip()); conn.send({"op": "hello"}); hello = conn.recv()
    rows = []
    for ti, task in enumerate(split["tasks"]):
        e = int(split["per_task"][task]["val"][0]); ep = eps.loc[e]; n = int(ep["length"])
        fr = {c: decode_episode_frames(a.src, ep, c) for c in CAMS}
        with h5py.File(os.path.join(a.conv, "val", SKILLS[ti], "demo_clean", "data", f"episode_{e:04d}.hdf5")) as f:
            A = f["joint_action/vector"][:]
            S = read_state_action(f.filename)[0].astype(np.float32)
            M = f["observation/mosaic3/rgb"]
            for t in np.linspace(0, n - 13, a.frames_per_ep).astype(int):
                conn.send({"op": "start", "skill": ti + 1, "task": task}); conn.recv()
                msg = {"op": "act", "state": S[t].tolist(), "images": {f"observation.images.{c}": [np.ascontiguousarray(fr[c][t]).tobytes(), list(fr[c][t].shape)] for c in CAMS}}
                conn.send(msg); r = conn.recv(); act = np.asarray(r["action"])
                direct.set_task(SKILLS[ti]); direct.gen.manual_seed(int(sc.get("seed", 0)))
                himg = cv2.imdecode(np.frombuffer(M[t], np.uint8), cv2.IMREAD_COLOR)
                dchunk = direct.predict_chunk(himg, S[t])
                rows.append({"episode": e, "skill": SKILLS[ti], "t": int(t), "ms": r["ms"],
                             "l1_vs_recorded": float(np.abs(act - A[t]).mean()), "l1_hold_baseline": float(np.abs(S[t] - A[t]).mean()),
                             "l1_direct_chunk0_vs_recorded": float(np.abs(dchunk[0] - A[t]).mean()),
                             "l1_server_vs_direct": float(np.abs(act - dchunk[0]).mean()),
                             "l1_chunk12_vs_recorded": float(np.abs(dchunk[:12] - A[t:t + 12]).mean()),
                             "l1_chunk12_hold_baseline": float(np.abs(S[t][None] - A[t:t + 12]).mean()),
                             "grip_pred": [round(float(act[7]), 3), round(float(act[15]), 3)], "grip_rec": [round(float(A[t][7]), 3), round(float(A[t][15]), 3)]})
                print(json.dumps(rows[-1]), flush=True)
    conn.send({"op": "bye"}); conn.recv(); conn.close()
    summ = {k: float(np.mean([r[k] for r in rows])) for k in ("l1_vs_recorded", "l1_hold_baseline", "l1_direct_chunk0_vs_recorded", "l1_server_vs_direct", "l1_chunk12_vs_recorded", "l1_chunk12_hold_baseline", "ms")}
    json.dump({"hello": hello, "server_config": sc, "summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print("SUMMARY", json.dumps(summ))
finally:
    srv.terminate(); srv.wait(timeout=30); os.remove(keyf)
