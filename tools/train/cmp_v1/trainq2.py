
"""Cross-Bot training queue on the DGX Spark, v3 (2026-11-24): ONE training job at a time, in jobs.json order. No cgroup/systemd memory caps (Dhruv). First fit in jobs.json
order: a job starts when MemAvailable minus its estimate stays >= RESERVE GiB; at most one launch per RAMP_S so the last
job's memory shows up before the next decision. Jobs started by an earlier runner are adopted by pid (exit code unknown:
finished = output_dir/checkpoints/last exists). jobs.json is re-read every loop. State status.json, samples mem.log."""
import json, os, subprocess, time
Q = os.path.dirname(os.path.abspath(__file__)); RESERVE = 6; RAMP_S = 150; MAX_RUNNING = 1   # Dhruv 2026-11-24: train one after another
def avail(): return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
def alive(pid):
    try:
        return "lerobot" in open(f"/proc/{pid}/cmdline").read()
    except OSError:
        return False
def outdir(j): return next(x.split("=", 1)[1] for x in j["cmd"] if x.startswith("--output_dir="))
st = json.load(open(f"{Q}/status.json")) if os.path.exists(f"{Q}/status.json") else {}
procs = {}; adopted = {n: v["pid"] for n, v in st.items() if v.get("state") == "running"}; last_launch = time.time()
env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.pop("HF_TOKEN", None)
while True:
    jobs = json.load(open(f"{Q}/jobs.json")); J = {j["name"]: j for j in jobs}
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for n, p in list(procs.items()):
        rc = p.poll()
        if rc is not None:
            st[n].update(state="done" if rc == 0 else "failed", rc=rc, ended=now); del procs[n]
    for n, pid in list(adopted.items()):
        if not alive(pid):
            fin = os.path.exists(os.path.join(outdir(J[n]), "checkpoints", "last")) if n in J else False
            st[n].update(state="done" if fin else "failed", rc=None, ended=now, note="adopted; judged by checkpoints/last"); del adopted[n]
    a = avail()
    if time.time() - last_launch > RAMP_S and len(procs) + len(adopted) < MAX_RUNNING:
        for j in jobs:
            if j["name"] in st or j.get("hold"): continue
            dep = j.get("after")
            if dep and (st.get(dep) or {}).get("state") == "failed":
                st[j["name"]] = {"state": "blocked", "reason": f"dependency {dep} failed", "ended": now}; continue
            if dep and (st.get(dep) or {}).get("state") != "done": break       # wait for the dependency (strict order)
            if a - j["est_gib"] >= RESERVE:
                log = open(f"{Q}/{j['name']}.log", "ab")
                p = subprocess.Popen(j["cmd"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True, cwd=os.path.expanduser("~"))
                procs[j["name"]] = p; last_launch = time.time()
                st[j["name"]] = {"state": "running", "pid": p.pid, "started": now, "avail_at_start_gib": round(a, 1), "est_gib": j["est_gib"]}
                break
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.replace("\n", " ")
    open(f"{Q}/mem.log", "a").write(f"{time.strftime('%H:%M:%S')} avail={a:.1f} running={','.join(list(procs) + list(adopted)) or '-'} gpu={gpu}\n")
    json.dump(st, open(f"{Q}/status.json", "w"), indent=1)
    pending = [j for j in jobs if j["name"] not in st and not j.get("hold")]
    if not procs and not adopted and not pending: break
    time.sleep(30)
