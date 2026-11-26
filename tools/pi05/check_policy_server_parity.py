"""Policy-server parity for the pi0.5 backend (counterpart of tools/wam/check_policy_server_replay.py): start
tools/eval/policy_server_pi05.py on a checkpoint, replay validation frames from the pi0.5 frame cache through the
socket protocol, run the same frames through Pi05XarmPolicy in this process, and compare the actions (both start from
the same sampling seed, so they must match exactly), plus per-call / per-chunk latency.
Frames in the cache are already 224x224 (resize_with_pad is then the identity), so this checks the server protocol,
task/stage handling, inpainting and voting path, not the camera resize.
    <rlc venv>/bin/python tools/pi05/check_policy_server_parity.py --ckpt <step dir> [--episodes 2 --steps 60]"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from multiprocessing.connection import Client
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from crossbot_pi05 import CAMERAS  # noqa: E402
from crossbot_pi05.data import EpisodeCache  # noqa: E402
from crossbot_pi05.policy import Pi05XarmPolicy  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=18797)
ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--steps", type=int, default=60); ap.add_argument("--out", default=None)
ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
a = ap.parse_args()
cache = EpisodeCache(os.environ.get("PI05_CACHE", os.path.expanduser("~/Dhruv/pi05/cache/xarm_serve100")), "val")
srv = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "eval", "policy_server_pi05.py"), "--ckpt", a.ckpt, "--port", str(a.port),
                        "--authkey-file", a.authkey_file], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    t0 = time.time()
    for line in srv.stdout:
        if "POLICY_SERVER_LISTENING" in line:
            break
        if time.time() - t0 > 900:
            raise SystemExit("server did not start")
    direct = Pi05XarmPolicy(a.ckpt)
    conn = Client(("127.0.0.1", a.port), authkey=open(a.authkey_file, "rb").read().strip())
    conn.send({"op": "hello"}); hello = conn.recv()
    diffs, ms, chunk_ms = [], [], []
    for i in range(min(a.episodes, len(cache.eps))):
        ep = cache.eps[i]; skill = ep["task_index"] + 1; ims = cache.images(i)
        conn.send({"op": "start", "skill": str(skill)}); assert conn.recv()["ok"]; direct.set_task(skill - 1)
        for t in range(min(a.steps, ep["T"])):
            frames = {f"observation.images.{cam}": np.ascontiguousarray(ims[cam][t]) for cam, _ in CAMERAS}
            conn.send({"op": "act", "images": {k: [v.tobytes(), list(v.shape)] for k, v in frames.items()}, "state": ep["state"][t].tolist()})
            r = conn.recv(); ms.append(r["ms"])
            if t % direct.execute == 0:
                chunk_ms.append(r["ms"])
            d = direct.act(frames, ep["state"][t])
            diffs.append(float(np.max(np.abs(np.asarray(r["action"]) - d))))
    out = {"ckpt": a.ckpt, "hello": hello, "calls": len(diffs), "max_abs_diff": max(diffs), "mean_abs_diff": float(np.mean(diffs)),
           "chunk_ms_median": float(np.median(chunk_ms)), "chunk_ms_p95": float(np.percentile(chunk_ms, 95)), "chunk_ms_first": chunk_ms[0],
           "call_ms_median": float(np.median(ms)), "chunks": len(chunk_ms)}
    print("PARITY " + json.dumps(out), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
finally:
    srv.terminate(); srv.wait(timeout=30)
