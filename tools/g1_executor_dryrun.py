"""Standalone dry run of the G1 live executor: write cmd/0001..0003 (pick, carry, place) by hand, wait for each result,
then STOP. Usage: python g1_executor_dryrun.py <run_dir/g1> [table] [route_json]"""
import json, sys, time
from pathlib import Path
d = Path(sys.argv[1]); (d / "cmd").mkdir(parents=True, exist_ok=True)
table = sys.argv[2] if len(sys.argv) > 2 else "table_a"
carry = {"object": "tray", "dest": table}
if len(sys.argv) > 3:
    carry["route"] = json.loads(sys.argv[3])
cmds = [("pick", {"object": "tray"}), ("carry", carry), ("place", {"object": "tray", "target": table})]
t0 = time.time()
while not (d / "ready.json").exists():
    if time.time() - t0 > 900: print("no ready.json"); sys.exit(1)
    time.sleep(1)
time.sleep(8)                                   # idle stepping before the first command
for i, (sk, pr) in enumerate(cmds, 1):
    seq = "%04d" % i
    c = {"seq": seq, "robot": "g1", "skill": sk, "params": pr, "t_wall": time.time()}
    tmp = d / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps(c)); tmp.replace(d / "cmd" / (seq + ".json"))
    print("sent", seq, sk, flush=True)
    t1 = time.time()
    while not (d / "res" / (seq + ".json")).exists():
        if time.time() - t1 > 1800: print("timeout", seq); (d / "STOP").write_text("driver timeout"); sys.exit(2)
        time.sleep(0.5)
    r = json.loads((d / "res" / (seq + ".json")).read_text()); print("res", seq, r["success"], r["failure_reason"], flush=True)
    time.sleep(5)                               # idle between commands
    if not r["success"]:
        break
time.sleep(5)
(d / "STOP").write_text("dry run done"); print("STOP", flush=True)
