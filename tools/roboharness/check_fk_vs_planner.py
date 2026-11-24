"""Cross-check crossbot.roboharness.kinematics against the cuRobo planner service `fk` op (protocol client only).
The planner serves ONE client at a time: run only when no simulation is using it.
    ~/Dhruv/envs/lerobot/bin/python tools/roboharness/check_fk_vs_planner.py --port 18735 --host 100.104.2.79"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crossbot.roboharness.kinematics import BimanualXArmFK
from crossbot.datagen.planner_client import Planner

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18735); ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--n", type=int, default=20); a = ap.parse_args()
fk = BimanualXArmFK(); pl = Planner(port=a.port, host=a.host); rng = np.random.default_rng(0); rows = []
for i in range(a.n):
    q = rng.uniform(-1.0, 1.0, 7).tolist(); side = ("left", "right")[i % 2]
    x, y = fk.ee(side, q), pl.fk(side=side, q=q)
    rows.append({"side": side, "dpos_m": float(np.linalg.norm(np.subtract(x["pos"], y["pos"]))), "dquat": float(1 - abs(np.dot(x["quat"], y["quat"])))})
print(json.dumps({"worst_dpos_m": max(r["dpos_m"] for r in rows), "worst_dquat": max(r["dquat"] for r in rows), "rows": rows}, indent=1))
