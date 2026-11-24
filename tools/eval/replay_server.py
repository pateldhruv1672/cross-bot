"""Contract test server: replays the RECORDED dataset actions of one training run (skills 1-4 = 4 consecutive episodes),
one action per request, holding the last action after a clip ends. Same protocol as policy_server.py. Not a policy."""
import argparse, glob, json, os, numpy as np, pyarrow.parquet as pq
from multiprocessing.connection import Listener
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--first-episode", type=int, required=True)
ap.add_argument("--port", type=int, default=18791); ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
a = ap.parse_args(); KEY = open(a.authkey_file, "rb").read().strip()
want = set(range(a.first_episode, a.first_episode + 4)); parts = []
for f in sorted(glob.glob(f"{a.root}/data/*/*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "action"]).to_pandas(); t = t[t.episode_index.isin(want)]
    if len(t): parts.append(t)
import pandas as pd; df = pd.concat(parts).sort_values(["episode_index", "frame_index"])
A = {k: np.stack(df[df.episode_index == a.first_episode + k - 1].action.to_numpy()) for k in range(1, 5)}
print(json.dumps({k: len(v) for k, v in A.items()}), flush=True); cur = {"k": 1, "i": 0}
with Listener(("127.0.0.1", a.port), authkey=KEY) as L:
    print("REPLAY_SERVER_LISTENING", a.port, flush=True)
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello": conn.send({"ok": True, "name": "replay_ep%d" % a.first_episode})
                elif op == "start": cur.update(k=m["skill"], i=0); conn.send({"ok": True})
                elif op == "act":
                    s = A[cur["k"]]; act = s[min(cur["i"], len(s) - 1)]; cur["i"] += 1
                    conn.send({"action": [float(x) for x in act], "ms": 0.0})
                elif op == "bye": conn.send({"ok": True}); break
        except EOFError:
            pass
        finally:
            conn.close()
