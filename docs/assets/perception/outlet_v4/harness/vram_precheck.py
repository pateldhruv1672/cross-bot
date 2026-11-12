"""Pre-launch VRAM/process check (run with any Python on the laptop BEFORE launching Isaac). Exit 0 = launch allowed."""
import json, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_guard as G
q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
tl = subprocess.run(["tasklist", "/FI", "IMAGENAME eq kit.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
kit = [int(r.split('","')[1]) for r in tl.strip().splitlines() if r.startswith('"kit.exe"')]
d = G.prelaunch_decision(G.parse_gpu_query(q), G.parse_apps(apps), kit)
json.dump(d, open(sys.argv[1], "w"), indent=1); print(json.dumps(d)); sys.exit(0 if d["launch"] else 3)
