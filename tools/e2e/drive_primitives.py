"""Send primitive calls to a live station executor and wait for each result (file protocol of the live executors).

Usage: python tools/e2e/drive_primitives.py --exec-dir <run>/station --calls calls.json [--stop] [--timeout 1800]
calls.json: [{"skill": "look", "params": {"target": "station"}}, ...]. This is a TEST driver that exercises the primitives;
it makes no decisions. Choosing which primitive to call is the robot team's planner (crossbot/agents/team/xarm)."""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--exec-dir", required=True); ap.add_argument("--calls", required=True)
ap.add_argument("--stop", action="store_true"); ap.add_argument("--timeout", type=float, default=1800.0)
ap.add_argument("--ready-timeout", type=float, default=1800.0)
a = ap.parse_args()
d = Path(a.exec_dir); (d / "cmd").mkdir(parents=True, exist_ok=True); (d / "res").mkdir(exist_ok=True)
calls = json.loads(Path(a.calls).read_text(encoding="utf-8"))
t0 = time.time()
while not (d / "ready.json").exists():
    if time.time() - t0 > a.ready_timeout:
        sys.exit("executor never became ready")
    time.sleep(2)
print("ready", (d / "ready.json").read_text(encoding="utf-8"), flush=True)
log = []
for i, c in enumerate(calls, 1):
    seq = "%04d" % (len(list((d / "cmd").glob("*.json"))) + 1)
    cmd = {"seq": seq, "robot": "xarm7_bimanual", "skill": c["skill"], "params": c.get("params", {})}
    tmp = d / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps(cmd), encoding="utf-8"); tmp.replace(d / "cmd" / (seq + ".json"))
    res_f = d / "res" / (seq + ".json"); t1 = time.time()
    while not res_f.exists():
        if time.time() - t1 > a.timeout:
            sys.exit("no result for %s after %.0f s" % (seq, a.timeout))
        time.sleep(1)
    r = json.loads(res_f.read_text(encoding="utf-8")); log.append(r)
    print(json.dumps({"seq": seq, "skill": cmd["skill"], "params": cmd["params"], "success": r.get("success"), "failure": r.get("failure_reason"),
                      "facts": r.get("facts"), "wall_s": r.get("wall_s"), "sim_s": (r.get("sim_t1") or 0) - (r.get("sim_t0") or 0)}), flush=True)
(d.parent / "driver_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
if a.stop:
    (d.parent / "STOP").write_text("driver done", encoding="utf-8")
