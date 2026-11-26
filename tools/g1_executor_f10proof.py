"""F10 proof driver (test caller standing in for the G1 Navigation agent): pick; carry WITHOUT params.route (team mode must
refuse); carry WITH a hand-supplied route; place. Usage: python g1_executor_f10proof.py <run_dir/g1> <table> '<route json>'"""
import json, sys, time
from pathlib import Path
d = Path(sys.argv[1]); (d / "cmd").mkdir(parents=True, exist_ok=True)
table, route = sys.argv[2], json.loads(sys.argv[3])
cmds = [("pick", {"object": "tray"}), ("carry", {"object": "tray", "dest": table}),
        ("carry", {"object": "tray", "dest": table, "route": route}), ("place", {"object": "tray", "target": table})]
t0 = time.time()
while not (d / "ready.json").exists():
    if time.time() - t0 > 900: sys.exit(1)
    time.sleep(1)
time.sleep(5)
for i, (sk, pr) in enumerate(cmds, 1):
    seq = "%04d" % i
    c = {"seq": seq, "robot": "g1", "skill": sk, "params": pr, "t_wall": time.time()}
    tmp = d / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps(c)); tmp.replace(d / "cmd" / (seq + ".json"))
    print("sent", seq, sk, "route" in pr, flush=True)
    t1 = time.time()
    while not (d / "res" / (seq + ".json")).exists():
        if time.time() - t1 > 1800: (d / "STOP").write_text("timeout"); sys.exit(2)
        time.sleep(0.5)
    r = json.loads((d / "res" / (seq + ".json")).read_text())
    print("res", seq, r["success"], r["failure_reason"], json.dumps(r.get("fallbacks")), flush=True)
    time.sleep(3)
    if not r["success"] and i != 2:
        break
time.sleep(5)
(d / "STOP").write_text("done"); print("STOP", flush=True)
