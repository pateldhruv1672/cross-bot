"""Cross-Bot laptop job act_s1_t25_delta (Dhruv 2026-11-24 11:09 PT: predict movement from the current position).
Waits until the running ACT queue (queue_act.py: act_s2 -> act_s3 -> act_s4) has finished and no lerobot-train process
is left, so act_s4 is never disturbed. Then:
  1. a 2-step smoke run of train_act_delta.py (checks the delta loader on this machine's spawn DataLoader: first-step
     L1 must be O(1), sidecar must be written) into runs/cmp_v1/act_s1_t25_delta_smoke;
  2. act_s1_t25_delta: the act_s2..s4 settings (30000 steps, batch 8, save 5000, num_workers 4, seed 0, lerobot 0.7.0,
     split_train25.json sha256 d2b230e2...8447, skill-1 train sample) with only the action target changed;
  3. copy checkpoints/last to the Spark (~/Dhruv/train/cmp_v1/act_s1_t25_delta/checkpoints/last), verified by sha256,
     with LAPTOP_PROVENANCE.json and LAPTOP_SHA256.json, exactly like queue_act.py.
State: status_delta.json next to this file. Usage: env/Scripts/python.exe delta/queue_act_delta.py"""
import hashlib, json, os, re, subprocess, sys, time
D = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(D)
ROOT = os.path.join(H, "data", "crossbot-serve100-rgb-train"); PY = os.path.join(H, "env", "Scripts", "python.exe")
OUT = os.path.join(H, "runs", "cmp_v1"); SPARK_OUT = "Dhruv/train/cmp_v1"; JOB = "act_s1_t25_delta"
STATS = os.path.join(D, "delta_stats_act_s1_t25.json"); STF = os.path.join(H, "status_delta.json")
S25_RAW = open(os.path.join(ROOT, "split_train25.json"), "rb").read(); S25 = json.loads(S25_RAW)
S25_SHA = hashlib.sha256(S25_RAW).hexdigest(); assert S25_SHA.startswith("d2b230e2") and S25_SHA.endswith("8447"), S25_SHA
EPS = sorted(next(v["train"] for v in S25["per_task"].values() if v["job"] == "act_s1"))
STATS_SHA = hashlib.sha256(open(STATS, "rb").read()).hexdigest()
st = json.load(open(STF, encoding="utf-8")) if os.path.exists(STF) else {}
def save():
    tmp = STF + ".tmp"; json.dump(st, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, STF)
def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")
def cmd(outdir, steps, save_freq):
    return [PY, os.path.join(D, "train_act_delta.py"), "--crossbot.delta_stats=" + STATS, "--policy.type=act",
            "--dataset.episodes=[" + ",".join(map(str, EPS)) + "]", "--output_dir=" + outdir, f"--steps={steps}", "--batch_size=8",
            f"--save_freq={save_freq}", "--num_workers=4", "--policy.push_to_hub=false", "--policy.device=cuda", "--dataset.root=" + ROOT,
            "--dataset.repo_id=dhruv1672/crossbot-serve100-rgb-train", "--trackio.enable=false", "--seed=0", "--log_freq=" + ("1" if steps <= 10 else "50")]
def busy():
    q = json.load(open(os.path.join(H, "status.json"), encoding="utf-8")) if os.path.exists(os.path.join(H, "status.json")) else {}
    s4 = q.get("act_s4", {}).get("state"); fin = "_queue" in q and q["_queue"].get("finished", "") >= q.get("act_s4", {}).get("started", "~")
    tl = subprocess.run(["tasklist", "/FI", "IMAGENAME eq lerobot-train.exe", "/NH"], capture_output=True, text=True).stdout
    return (s4 not in ("done", "failed")) or (not fin) or ("lerobot-train.exe" in tl), {"act_s4": s4, "queue_finished": fin}
def last_dir(outdir):
    c = os.path.join(outdir, "checkpoints"); l = os.path.join(c, "last")
    if os.path.isdir(os.path.join(l, "pretrained_model")): return os.path.realpath(l)
    steps = sorted(d for d in os.listdir(c) if d.isdigit()) if os.path.isdir(c) else []
    return os.path.join(c, steps[-1]) if steps and os.path.isdir(os.path.join(c, steps[-1], "pretrained_model")) else None
def tree_sha(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f); h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
            out[os.path.relpath(p, d).replace("\\", "/")] = h.hexdigest()
    return out
def rate(log):
    try: txt = open(log, encoding="utf-8", errors="replace").read()[-200000:]
    except OSError: return None
    m = re.findall(r"step:(\d+(?:\.\d+)?)([KM]?) ", txt); return m[-1] if m else None
def run(outdir, log, steps, save_freq, key):
    if os.path.exists(outdir):
        os.replace(outdir, outdir + "_superseded_" + time.strftime("%H%M%S"))
    st[key] = {"state": "running", "started": now(), "log": log, "cmd": cmd(outdir, steps, save_freq), "n_episodes": len(EPS)}; save()
    t0 = time.time()
    with open(log, "ab") as fh:
        p = subprocess.Popen(cmd(outdir, steps, save_freq), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=ENV, cwd=H)
        st[key]["pid"] = p.pid; save()
        while p.poll() is None:
            time.sleep(60 if steps > 100 else 10); st[key]["progress"] = rate(log); st[key]["elapsed_s"] = round(time.time() - t0); save()
    ld = last_dir(outdir); side = ld and os.path.exists(os.path.join(ld, "pretrained_model", "crossbot_action_space.json"))
    st[key].update(rc=p.returncode, ended=now(), wall_s=round(time.time() - t0), last=ld, sidecar=bool(side),
                   state="done" if (p.returncode == 0 and ld and side) else "failed"); save()
    return st[key]["state"] == "done"
def copy_to_spark(src):
    sums = tree_sha(src); man = os.path.join(H, f"{JOB}_last_sha256.json"); json.dump(sums, open(man, "w", encoding="utf-8"), indent=1)
    dst = f"{SPARK_OUT}/{JOB}/checkpoints"; tmp = f"{dst}/last.incoming"
    if subprocess.run(["ssh", "spark", f"test -e {dst}/last"]).returncode == 0:
        return {"state": "skipped", "reason": "Spark already has checkpoints/last; not overwritten"}
    r = subprocess.run(["ssh", "spark", f"mkdir -p {dst} && rm -rf {tmp}"]).returncode
    r = r or subprocess.run(["scp", "-r", "-q", src, f"spark:{tmp}"]).returncode
    if r: return {"state": "failed", "reason": f"scp rc={r}"}
    lines = subprocess.run(["ssh", "spark", f"cd {tmp} && find . -type f -print0 | xargs -0 sha256sum"], capture_output=True, text=True).stdout
    remote = {l.split("  ", 1)[1][2:]: l.split("  ", 1)[0] for l in lines.splitlines() if "  " in l}
    if remote != sums: return {"state": "failed", "reason": "sha256 mismatch", "n_local": len(sums), "n_remote": len(remote)}
    prov = {"trained_on": "RTX 5080 Laptop GPU (IDS-TWIN-LAB-02)", "lerobot": "0.7.0", "source_dir": src, "episodes": EPS, "train_fraction": 0.25,
            "split_file": "split_train25.json", "split_sha256": S25_SHA, "action_target": "delta_state (arm joints relative to the chunk-start state; grippers absolute)",
            "delta_stats_file": os.path.basename(STATS), "delta_stats_sha256": STATS_SHA, "trainer": "delta/train_act_delta.py", "files": len(sums), "copied": now()}
    pp = os.path.join(H, f"{JOB}_provenance.json"); open(pp, "w", encoding="utf-8").write(json.dumps(prov, indent=1))
    subprocess.run(["scp", "-q", pp, f"spark:{tmp}/LAPTOP_PROVENANCE.json"]); subprocess.run(["scp", "-q", man, f"spark:{tmp}/LAPTOP_SHA256.json"])
    r = subprocess.run(["ssh", "spark", f"mv {tmp} {dst}/last"]).returncode
    return {"state": "done" if r == 0 else "failed", "files": len(sums), "at": now()}

ENV = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1"); ENV.pop("HF_TOKEN", None)
ENV["PATH"] = os.path.join(H, "ffmpeg", "Library", "bin") + os.pathsep + ENV.get("PATH", "")
os.makedirs(OUT, exist_ok=True)
st["_waiter"] = {"state": "waiting for act_s4 / queue_act.py to finish", "since": now(), "pid": os.getpid(), "split_sha256": S25_SHA, "stats_sha256": STATS_SHA}; save()
while True:
    b, info = busy(); st["_waiter"].update(last_check=now(), **info); save()
    if not b: break
    time.sleep(120)
st["_waiter"]["state"] = "released"; st["_waiter"]["released"] = now(); save()
smoke_out = os.path.join(OUT, JOB + "_smoke2"); smoke_log = os.path.join(OUT, JOB + "_smoke2.log")
ok = run(smoke_out, smoke_log, 2, 2, "smoke")
if ok:
    txt = open(smoke_log, encoding="utf-8", errors="replace").read(); l1 = [float(x) for x in re.findall(r"l1_loss:([0-9.]+)", txt)]
    st["smoke"]["first_l1"] = l1[0] if l1 else None; ok = bool(l1) and l1[0] < 5.0
    if not ok: st["smoke"]["state"] = "failed"; st["smoke"]["reason"] = "first-step L1 not O(1): delta transform not applied"
    save()
if ok:
    outdir = os.path.join(OUT, JOB)
    if run(outdir, os.path.join(OUT, JOB + ".log"), 30000, 5000, JOB):
        st[JOB]["spark"] = copy_to_spark(last_dir(outdir)); save()
st["_queue"] = {"finished": now(), "ok": bool(ok and st.get(JOB, {}).get("state") == "done")}; save()
